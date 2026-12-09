import random
import re
import time

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.config import (QUIZ_CONTEXT_CHARS, QUIZ_MODEL, QUIZ_PER_BATCH, QUIZ_MIN_PER_PAGE,
                        QUIZ_CHARS_PER_QUESTION, QUIZ_BATCH_PAUSE, MAX_QUESTIONS)
from src.llm import get_llm, safe_invoke


# ---------------- schemas ----------------
class MCQ(BaseModel):
    question: str = Field(description="A clear question answerable from the text only")
    options: list[str] = Field(description="Exactly 4 answer options, without A/B/C/D letters")
    correct_index: int = Field(description="Index (0 to 3) of the correct option")
    explanation: str = Field(description="One or two sentences explaining the correct answer")
    page: int = Field(description="Page number where the answer is found")


class Quiz(BaseModel):
    questions: list[MCQ]


class ShortQ(BaseModel):
    question: str
    model_answer: str = Field(description="A correct answer in 1 to 3 sentences")
    page: int


class ShortSet(BaseModel):
    questions: list[ShortQ]


class Grade(BaseModel):
    score: int = Field(description="Integer from 0 to 5")
    feedback: str = Field(description="Short feedback: what was right, what was missing")


# ---------------- prompts ----------------
MCQ_PROMPT = ChatPromptTemplate.from_template(
    "You are an exam setter. Using ONLY the TEXT below, write exactly {n} multiple-choice "
    "questions of {difficulty} difficulty.\n"
    "Rules: 4 options each, exactly one correct, plausible wrong options, no "
    "'all of the above', each question about a DIFFERENT fact or concept, and each "
    "question must state the page number from the [Page N] markers where the answer is.\n\n"
    "TEXT:\n{context}")

SHORT_PROMPT = ChatPromptTemplate.from_template(
    "You are an exam setter. Using ONLY the TEXT below, write {n} short-answer "
    "questions of {difficulty} difficulty about different concepts, each with a correct "
    "model answer (1 to 3 sentences) and the page number from the [Page N] markers.\n\n"
    "TEXT:\n{context}")

GRADE_PROMPT = ChatPromptTemplate.from_template(
    "You are a strict but fair examiner. Grade the STUDENT ANSWER only against the "
    "MODEL ANSWER.\nScoring: 5 = fully correct, 3 to 4 = mostly correct, 1 to 2 = partly "
    "correct, 0 = wrong or unrelated.\n\nQUESTION: {question}\nMODEL ANSWER: {model_answer}\n"
    "STUDENT ANSWER: {student_answer}")


# ---------------- scope helpers ----------------
def _usable(pages, scope: dict) -> list:
    """Pages inside the scope that contain text."""
    return [p for p in pages
            if scope["start"] <= p.metadata["page"] <= scope["end"] and p.page_content.strip()]


def max_questions(pages, scope: dict) -> int:
    """How many questions this scope can reasonably support (1 to MAX_QUESTIONS)."""
    chars = sum(len(p.page_content) for p in _usable(pages, scope))
    return max(1, min(MAX_QUESTIONS, chars // QUIZ_CHARS_PER_QUESTION))


def _split_even(items: list, k: int) -> list[list]:
    """Split a list into k contiguous groups of nearly equal size."""
    size, rem = divmod(len(items), k)
    out, start = [], 0
    for i in range(k):
        end = start + size + (1 if i < rem else 0)
        out.append(items[start:end])
        start = end
    return out


def _context(pages_list: list, max_chars: int = QUIZ_CONTEXT_CHARS):
    """Sample pages at random (kept in book order) and return (text, allowed_page_numbers)."""
    if not pages_list:
        return "", set()
    k = max(1, max_chars // QUIZ_MIN_PER_PAGE)            # about 11 pages per request
    chosen = pages_list
    if len(pages_list) > k:
        chosen = sorted(random.sample(pages_list, k), key=lambda p: p.metadata["page"])
    per_page = min(3000, max_chars // len(chosen))
    text = "\n\n".join(f"[Page {p.metadata['page']}] {p.page_content[:per_page]}"
                       for p in chosen)
    return text, {p.metadata["page"] for p in chosen}


# ---------------- validation and duplicates ----------------
def _valid_mcq(q: MCQ, allowed_pages: set) -> bool:
    return (
        bool(q.question.strip())
        and len(q.options) == 4
        and len({o.strip().lower() for o in q.options}) == 4
        and 0 <= q.correct_index < 4
        and q.page in allowed_pages           # the page must be one the model really saw
    )


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _is_duplicate(q: MCQ, kept: list[MCQ]) -> bool:
    a = _tokens(q.question)
    for k in kept:
        b = _tokens(k.question)
        if a and b and len(a & b) / len(a | b) > 0.7:      # more than 70% word overlap
            return True
    return False


def _shuffle(q: MCQ) -> MCQ:
    correct = q.options[q.correct_index]
    random.shuffle(q.options)
    q.correct_index = q.options.index(correct)
    return q


# ---------------- MCQ generation ----------------
def _quiz_batch(segment: list, quota: int, difficulty: str) -> list[MCQ]:
    """One LLM call for one segment of the scope. Returns valid questions only."""
    context, allowed = _context(segment)
    if not context:
        return []
    chain = MCQ_PROMPT | get_llm(model=QUIZ_MODEL, temperature=0.5).with_structured_output(Quiz)
    try:
        quiz = safe_invoke(chain, {"n": quota + 2, "difficulty": difficulty,
                                   "context": context}, retries=6)
    except Exception:
        return []                                         # skip this batch; top-up will cover it
    return [q for q in quiz.questions if _valid_mcq(q, allowed)]


def generate_quiz(pages, scope: dict, n: int = 5, difficulty: str = "medium",
                  progress=None, shuffle_order: bool = False) -> list[dict]:
    """scope = {'start': int, 'end': int, 'title': str}. Works for 1 to MAX_QUESTIONS questions."""
    usable = _usable(pages, scope)
    if not usable:
        raise ValueError("No readable text in this selection.")

    n = max(1, min(int(n), MAX_QUESTIONS))
    n_batches = min(max(1, -(-n // QUIZ_PER_BATCH)), len(usable))
    segments = _split_even(usable, n_batches)
    base, rem = divmod(n, n_batches)
    quotas = [base + (1 if i < rem else 0) for i in range(n_batches)]

    kept: list[MCQ] = []
    for i, (segment, quota) in enumerate(zip(segments, quotas)):
        got: list[MCQ] = []
        for q in _quiz_batch(segment, quota, difficulty):
            if not _is_duplicate(q, kept + got):
                got.append(q)
        kept += got[:quota]
        if progress:
            progress(i + 1, n_batches)
        if i < n_batches - 1:
            time.sleep(QUIZ_BATCH_PAUSE)

    for _ in range(2):                                    # top-up rounds if something is missing
        missing = n - len(kept)
        if missing <= 0:
            break
        for q in _quiz_batch(random.choice(segments), missing, difficulty):
            if len(kept) >= n:
                break
            if not _is_duplicate(q, kept):
                kept.append(q)

    if not kept:
        raise RuntimeError("Could not generate a valid quiz. Please try again.")

    if shuffle_order:
        random.shuffle(kept)
    else:
        kept.sort(key=lambda q: q.page)                   # follow the book's order
    return [_shuffle(q).model_dump() for q in kept[:n]]


# ---------------- MCQ grading (deterministic) ----------------
def _label(pct: float) -> str:
    if pct >= 85: return "Excellent"
    if pct >= 70: return "Good"
    if pct >= 50: return "Needs revision"
    return "Please review the chapter again"


def grade_quiz(questions: list[dict], answers: list[int | None]) -> dict:
    results, score = [], 0
    for q, a in zip(questions, answers):
        ok = a is not None and a == q["correct_index"]
        score += int(ok)
        results.append({
            "question": q["question"], "chosen": a, "correct_index": q["correct_index"],
            "correct": ok, "options": q["options"],
            "explanation": q["explanation"], "page": q["page"],
        })
    total = len(questions)
    pct = round(100 * score / total, 1) if total else 0.0
    return {"score": score, "total": total, "percentage": pct,
            "grade": _label(pct), "results": results}


# ---------------- short-answer quiz (the model examines) ----------------
def generate_short_questions(pages, scope: dict, n: int = 3, difficulty: str = "medium"):
    usable = _usable(pages, scope)
    context, allowed = _context(usable)
    if not context:
        raise ValueError("No readable text in this selection.")
    chain = SHORT_PROMPT | get_llm(model=QUIZ_MODEL, temperature=0.5).with_structured_output(ShortSet)
    out = safe_invoke(chain, {"n": n, "difficulty": difficulty, "context": context})
    result = [q.model_dump() for q in out.questions if q.page in allowed][:n]
    if not result:
        raise RuntimeError("Could not generate valid questions. Please try again.")
    return result


def grade_short_answer(question: dict, student_answer: str) -> dict:
    if not student_answer.strip():
        return {"score": 0, "feedback": "No answer given."}
    chain = GRADE_PROMPT | get_llm(temperature=0).with_structured_output(Grade)
    g = safe_invoke(chain, {"question": question["question"],
                            "model_answer": question["model_answer"],
                            "student_answer": student_answer})
    return {"score": max(0, min(5, g.score)), "feedback": g.feedback}


def grade_short_quiz(questions: list[dict], answers: list[str]) -> dict:
    results, total = [], 0
    for q, a in zip(questions, answers):
        g = grade_short_answer(q, a or "")
        total += g["score"]
        results.append({**q, "student_answer": a or "", **g})
        time.sleep(0.5)
    max_score = 5 * len(questions)
    pct = round(100 * total / max_score, 1) if max_score else 0.0
    return {"score": total, "total": max_score, "percentage": pct,
            "grade": _label(pct), "results": results}