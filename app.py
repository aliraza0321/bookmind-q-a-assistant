from src.pipeline import process_upload
from src.summarizer import summarize_chapter, summarize_book, estimate_calls
import math
from src.config import (LLM_MODEL, MAX_MB, MAX_PAGES, SUMMARY_FAST_SECTIONS,
                        CHAPTER_FAST_SECTIONS, QUIZ_PER_BATCH)
from src.quiz import (generate_quiz, grade_quiz, generate_short_questions,
                      grade_short_quiz, max_questions)
# ---- SQLite fix for deployment (must stay at the very top) ----
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import streamlit as st

from src.config import LLM_MODEL
from src.loader import ScannedPDFError
from src.pipeline import process_upload, MAX_MB
from src.qa import answer_question, rewrite_question
from src.quiz import (generate_quiz, grade_quiz,
                      generate_short_questions, grade_short_quiz)
from src.summarizer import summarize_chapter, summarize_book
from src.vectorstore import get_embeddings

st.set_page_config(page_title="BookMind", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model (first time only)...")
def load_models():
    return get_embeddings()


def init_state():
    defaults = {"doc": None, "messages": [], "summaries": {},
                "quiz": None, "report": None, "quiz_id": 0}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def reset_for_new_doc():
    st.session_state.messages = []
    st.session_state.summaries = {}
    st.session_state.quiz = None
    st.session_state.report = None


def chapter_picker(label: str, key: str, doc: dict):
    """Select a detected chapter or a custom page range. Returns a chapter dict or None."""
    chapters, total = doc["chapters"], len(doc["pages"])
    options = [f"{c['id']}. {c['title']} (pages {c['start']} to {c['end']})" for c in chapters]
    options.append("Custom page range")
    choice = st.selectbox(label, options, key=key)

    if choice != "Custom page range":
        return chapters[options.index(choice)]

    c1, c2 = st.columns(2)
    start = c1.number_input("From page", 1, total, 1, key=f"{key}_start")
    end = c2.number_input("To page", 1, total, min(total, 10), key=f"{key}_end")
    if start > end:
        st.warning("'From page' must be smaller than or equal to 'To page'.")
        return None
    return {"id": 0, "title": f"Pages {int(start)} to {int(end)}",
            "start": int(start), "end": int(end)}

def sidebar():
    with st.sidebar:
        st.title("📚 BookMind")
        st.caption("Ask questions, get summaries and practise quizzes from your own book.")
        file = st.file_uploader("Upload a PDF", type=["pdf"])
        st.caption(f"Limit: {MAX_MB} MB and {MAX_PAGES} pages. Large books take a few minutes to index the first time.")

        if file is None:
            if st.session_state.doc is not None:
                st.session_state.doc = None
                reset_for_new_doc()
        else:
            key = f"{file.name}-{file.size}"
            current = st.session_state.doc
            if current is None or current["upload_key"] != key:
                if file.size > MAX_MB * 1024 * 1024:
                    st.error(f"This file is larger than {MAX_MB} MB.")
                else:
                    bar = st.progress(0, text="Starting...")

                    def on_progress(stage, done, total):
                        if stage == "read":
                            bar.progress(0.3 * done / total, text=f"Reading page {done} of {total}")
                        else:
                            bar.progress(0.3 + 0.7 * done / total,
                                         text=f"Indexing page {done} of {total}")
                    try:
                        doc = process_upload(file, file.name, progress=on_progress)
                        doc["upload_key"] = key
                        reset_for_new_doc()
                        st.session_state.doc = doc
                    except ScannedPDFError as e:
                        st.session_state.doc = None
                        st.error(str(e))
                    except Exception as e:
                        st.session_state.doc = None
                        st.error(f"Could not process this file: {e}")
                    finally:
                        bar.empty()

        doc = st.session_state.doc
        if doc:
            st.success("Book ready")
            st.markdown(f"**{doc['name']}**")
            st.caption(f"{len(doc['pages'])} pages · {len(doc['chapters'])} sections · "
                       f"{doc['chunks']} passages indexed")
            if doc["empty_pages"] > 0.1 * len(doc["pages"]):
                st.warning(f"{doc['empty_pages']} pages have no readable text (maybe scanned "
                           "images). Answers will only cover the readable pages.")
            if st.button("Clear chat history"):
                st.session_state.messages = []
                st.rerun()
        st.divider()
        st.caption(f"Model: {LLM_MODEL}")
        st.caption("Answers come only from your uploaded book.")


def render_assistant(r: dict):
    if r["refused"]:
        st.warning(r["answer"])
    else:
        st.markdown(r["answer"])
    if r.get("pages"):
        st.caption("Pages used: " + ", ".join(str(p) for p in r["pages"]))
    if r.get("sources"):
        with st.expander("Show source passages"):
            for s in r["sources"]:
                st.markdown(f"**Page {s['page']}** · {s['chapter']} · distance {s['distance']}")
                st.write(s["text"])
                st.divider()


def tab_ask(doc: dict):
    scope = st.selectbox("Search in", ["Whole book"] + [c["title"] for c in doc["chapters"]],
                         key="ask_scope")
    chapter = None if scope == "Whole book" else scope

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                render_assistant(m)
            else:
                st.markdown(m["content"])

    q = st.chat_input("Ask about any concept from your book...")
    if not q:
        return

    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages if not m.get("refused")]
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Searching your book..."):
            try:
                standalone = rewrite_question(history, q)
                r = answer_question(doc["vs"], standalone, chapter=chapter)
            except Exception as e:
                r = {"answer": f"Something went wrong: {e}. Please try again in a moment.",
                     "pages": [], "refused": True, "sources": []}
        render_assistant(r)
    st.session_state.messages.append({"role": "assistant", "content": r["answer"],
                                      "pages": r["pages"], "refused": r["refused"],
                                      "sources": r["sources"]})

def show_summary(title: str, text: str, filename: str):
    st.markdown(text)
    st.download_button("Download summary", data=f"# {title}\n\n{text}",
                       file_name=filename, mime="text/markdown")


def est_minutes(calls: int) -> int:
    return max(1, round(calls * 3 / 60))        # about 3 seconds per call


def tab_summary(doc: dict):
    mode = st.radio("What do you want to summarize?",
                    ["A chapter or page range", "The whole book"], horizontal=True)
    cache = st.session_state.summaries
    pages = doc["pages"]

    if mode == "A chapter or page range":
        c1, c2 = st.columns([3, 1])
        with c1:
            chapter = chapter_picker("Chapter", "sum_ch", doc)
        with c2:
            style = st.radio("Style", ["short", "detailed"])

        fast = False
        if chapter:
            full_calls = estimate_calls(pages, [chapter])
            fast = st.checkbox("Fast mode (reads sections spread evenly across the chapter)",
                               value=full_calls > 12)
            n = estimate_calls(pages, [chapter], CHAPTER_FAST_SECTIONS if fast else None)
            st.caption(f"About {n} AI calls, roughly {est_minutes(n)} min."
                       + (" Sampled summary: it may skip some details." if fast else ""))

        if st.button("Summarize", type="primary") and chapter:
            key = (doc["doc_id"], chapter["start"], chapter["end"], style, fast)
            if key not in cache:
                with st.spinner("Summarizing... long chapters can take a few minutes."):
                    try:
                        cache[key] = summarize_chapter(
                            pages, chapter, style,
                            max_sections=CHAPTER_FAST_SECTIONS if fast else None)
                    except Exception as e:
                        st.error(f"Could not summarize: {e}")
            st.session_state["last_summary_key"] = key

        key = st.session_state.get("last_summary_key")
        if key and key in cache and key[0] == doc["doc_id"]:
            st.subheader(f"Summary (pages {key[1]} to {key[2]})")
            show_summary(f"Summary pages {key[1]}-{key[2]}", cache[key],
                         f"summary_pages_{key[1]}_{key[2]}.md")
    else:
        kind = st.radio("Mode", ["Quick overview (samples each chapter)",
                                 "Thorough (reads everything)"], horizontal=True)
        quick = kind.startswith("Quick")
        max_sec = SUMMARY_FAST_SECTIONS if quick else None
        n = estimate_calls(pages, doc["chapters"], max_sec, book=True)
        st.caption(f"About {n} AI calls, roughly {est_minutes(n)} min.")
        if not quick and n > 60:
            st.warning("Thorough mode on a long book makes many AI calls. It can hit the free "
                       "rate limits and take a long time. Quick overview is recommended.")

        key = (doc["doc_id"], "book", quick)
        if st.button("Summarize the whole book", type="primary") and key not in cache:
            bar = st.progress(0, text="Summarizing chapters...")
            try:
                cache[key] = summarize_book(
                    pages, doc["chapters"], max_sections=max_sec,
                    progress=lambda i, t: bar.progress(i / t, text=f"Chapter {i} of {t}"))
            except Exception as e:
                st.error(f"Could not summarize the book: {e}")
            finally:
                bar.empty()

        if key in cache:
            res = cache[key]
            st.subheader("Book overview")
            if quick:
                st.caption("Quick overview: built from sections sampled across each chapter. "
                           "Use Ask for specific details.")
            st.markdown(res["overview"])
            full = f"# Book overview\n\n{res['overview']}\n\n" + "\n\n".join(
                f"## {c['title']} (pages {c['start']} to {c['end']})\n\n{c['summary']}"
                for c in res["chapters"])
            st.download_button("Download full summary", data=full,
                               file_name="book_summary.md", mime="text/markdown")
            st.subheader("Chapter by chapter")
            for c in res["chapters"]:
                with st.expander(f"{c['title']} (pages {c['start']} to {c['end']})"):
                    st.markdown(c["summary"])

def quiz_form(quiz: dict):
    qid = quiz["id"]
    st.markdown(f"**Quiz on:** {quiz['chapter']}")
    if quiz.get("note"):
        st.info(quiz["note"])
    st.caption(f"{len(quiz['questions'])} questions. Scroll down to submit your answers.")
    with st.form(f"quiz_form_{qid}"):
        answers = []
        for i, q in enumerate(quiz["questions"]):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            if quiz["kind"] == "Multiple choice":
                a = st.radio("Choose one", list(range(4)), index=None,
                             format_func=lambda j, opts=q["options"]: f"{'ABCD'[j]}) {opts[j]}",
                             key=f"q{qid}_{i}", label_visibility="collapsed")
            else:
                a = st.text_area("Your answer", key=f"q{qid}_{i}",
                                 label_visibility="collapsed", height=90)
            answers.append(a)
        submitted = st.form_submit_button("Submit answers", type="primary")

    if submitted:
        with st.spinner("Marking your answers..."):
            try:
                if quiz["kind"] == "Multiple choice":
                    report = grade_quiz(quiz["questions"], answers)
                else:
                    report = grade_short_quiz(quiz["questions"], answers)
            except Exception as e:
                st.error(f"Could not mark the quiz: {e}")
                return
        st.session_state.report = report
        st.rerun()


def show_report(quiz: dict, report: dict):
    c1, c2, c3 = st.columns(3)
    c1.metric("Marks", f"{report['score']} / {report['total']}")
    c2.metric("Percentage", f"{report['percentage']}%")
    c3.metric("Result", report["grade"])
    st.progress(min(report["percentage"] / 100, 1.0))
    if quiz["kind"] == "Multiple choice":
        wrong_pages = sorted({r["page"] for r in report["results"] if not r["correct"]})
        if wrong_pages:
            st.warning("Pages to revise: " + ", ".join(str(p) for p in wrong_pages))
    for i, r in enumerate(report["results"], 1):
        if quiz["kind"] == "Multiple choice":
            label = "Correct" if r["correct"] else "Wrong"
            with st.expander(f"Q{i} [{label}] {r['question']}", expanded=not r["correct"]):
                chosen = ("No answer" if r["chosen"] is None
                          else f"{'ABCD'[r['chosen']]}) {r['options'][r['chosen']]}")
                right = f"{'ABCD'[r['correct_index']]}) {r['options'][r['correct_index']]}"
                st.write(f"**Your answer:** {chosen}")
                st.write(f"**Correct answer:** {right}")
                st.info(f"{r['explanation']} (Page {r['page']})")
        else:
            with st.expander(f"Q{i} [{r['score']}/5] {r['question']}", expanded=r["score"] < 4):
                st.write(f"**Your answer:** {r['student_answer'] or 'No answer'}")
                st.write(f"**Model answer:** {r['model_answer']} (Page {r['page']})")
                st.info(r["feedback"])

    b1, b2 = st.columns(2)
    if b1.button("Retake the same quiz"):
        st.session_state.quiz_id += 1
        quiz["id"] = st.session_state.quiz_id
        st.session_state.report = None
        st.rerun()
    if b2.button("New quiz"):
        st.session_state.quiz = None
        st.session_state.report = None
        st.rerun()


MCQ_TYPE = "Multiple choice"
SCOPE_CHAPTER = "A chapter or page range"
SCOPE_PERCENT = {
    "First 25% of the book": 0.25,
    "First 50% of the book (half)": 0.50,
    "First 75% of the book": 0.75,
    "Whole book": 1.0,
}


def quiz_scope(doc: dict):
    """Let the user choose what the quiz covers. Returns a scope dict or None."""
    total = len(doc["pages"])
    choice = st.selectbox("Quiz from", [SCOPE_CHAPTER] + list(SCOPE_PERCENT), key="quiz_scope")
    if choice == SCOPE_CHAPTER:
        return chapter_picker("Chapter", "quiz_ch", doc)
    end = max(1, math.ceil(total * SCOPE_PERCENT[choice]))
    return {"id": 0, "title": f"{choice} (pages 1 to {end})", "start": 1, "end": end}


def tab_quiz(doc: dict):
    c1, c2 = st.columns(2)
    kind = c1.radio("Quiz type", [MCQ_TYPE, "Short answer"], horizontal=True)
    difficulty = c2.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
    scope = quiz_scope(doc)

    if scope:
        cap = max_questions(doc["pages"], scope)
        if kind != MCQ_TYPE:
            cap = min(cap, 10)              # short answers are graded one by one, keep them few
        st.caption(f"Pages {scope['start']} to {scope['end']}: "
                   f"up to {cap} questions can be made from this text.")
        n = st.slider("Number of questions", 1, cap, min(10, cap)) if cap > 1 else 1
        shuffle = st.checkbox("Shuffle question order", value=False,
                              help="Off: questions follow the order of the book.")
        if kind == MCQ_TYPE and n > QUIZ_PER_BATCH:
            calls = -(-n // QUIZ_PER_BATCH)
            st.caption(f"Large quiz: about {calls} AI requests, roughly "
                       f"{max(1, round(calls * 10 / 60))} min.")

        if st.button("Generate quiz", type="primary"):
            bar = st.progress(0, text="Writing questions from the book...")
            try:
                if kind == MCQ_TYPE:
                    qs = generate_quiz(
                        doc["pages"], scope, n=n, difficulty=difficulty, shuffle_order=shuffle,
                        progress=lambda i, t: bar.progress(
                            i / t, text=f"Writing questions: part {i} of {t}"))
                else:
                    qs = generate_short_questions(doc["pages"], scope, n=n,
                                                  difficulty=difficulty)
                st.session_state.quiz_id += 1
                note = ""
                if len(qs) < n:
                    note = (f"Only {len(qs)} of {n} requested questions could be generated "
                            "(AI rate limit or not enough distinct material). "
                            "You can generate again for a fresh set.")
                st.session_state.quiz = {"kind": kind, "chapter": scope["title"],
                                         "questions": qs, "id": st.session_state.quiz_id,
                                         "note": note}
                st.session_state.report = None
            except Exception as e:
                st.error(f"Could not create the quiz: {e}")
            finally:
                bar.empty()

    quiz, report = st.session_state.quiz, st.session_state.report
    if quiz and report is None:
        st.divider()
        quiz_form(quiz)
    elif quiz and report:
        st.divider()
        st.subheader("Your result")
        show_report(quiz, report)

def landing():
    st.markdown("### Turn any book into a personal tutor")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Ask**  \nGet answers with page numbers. If it is not in the book, BookMind says so.")
    c2.markdown("**Summarize**  \nChapter summaries or the whole book in minutes.")
    c3.markdown("**Practise**  \nGenerate a quiz for any chapter, solve it and get marks.")
    st.info("Upload a text-based PDF in the sidebar to begin.")


def main():
    init_state()
    load_models()
    sidebar()

    st.title("BookMind")
    doc = st.session_state.doc
    if doc is None:
        landing()
        return

    t1, t2, t3 = st.tabs(["Ask", "Summary", "Quiz"])
    with t1:
        tab_ask(doc)
    with t2:
        tab_summary(doc)
    with t3:
        tab_quiz(doc)


main()