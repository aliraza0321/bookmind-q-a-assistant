import time
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import SECTION_CHARS, LLM_MODEL_FAST
from src.llm import get_llm, safe_invoke
from src.config import SECTION_CHARS, LLM_MODEL_FAST, SUMMARY_FAST_SECTIONS
MAP_PROMPT = ChatPromptTemplate.from_template(
    "Summarize the following part of a book for a student.\n"
    "Use ONLY the text. Keep key concepts, definitions, formulas and examples.\n"
    "Keep page markers like (Page 12) for important points.\n\n"
    "TEXT:\n{text}\n\nSUMMARY:")

REDUCE_PROMPT = ChatPromptTemplate.from_template(
    "Below are partial summaries of {scope}. Combine them into ONE {style}.\n"
    "Use ONLY the given summaries. Do not add outside knowledge.\n\n"
    "{summaries}\n\nFINAL RESULT:")

STYLES = {
    "short": "short summary (about 150 words) followed by '5 key points' as bullets",
    "detailed": ("detailed study summary with the headings: Main Topics, Key Concepts "
                 "and Definitions, Important Points, Quick Revision Notes"),
    "book": ("book overview: first a 3 to 5 sentence description of the whole book, "
             "then the main topics as bullets"),
}


def chapter_text(pages, chapter: dict) -> str:
    sel = [p for p in pages if chapter["start"] <= p.metadata["page"] <= chapter["end"]]
    return "\n\n".join(f"[Page {p.metadata['page']}] {p.page_content}"
                       for p in sel if p.page_content)




def _even_sample(items: list, m: int | None) -> list:
    """Pick m items spread evenly from start to end."""
    n = len(items)
    if m is None or n <= m:
        return items
    if m == 1:
        return [items[n // 2]]
    idx = sorted({round(i * (n - 1) / (m - 1)) for i in range(m)})
    return [items[i] for i in idx]


def _map(text: str, max_sections: int | None = None, pause: float = 1.0) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=SECTION_CHARS, chunk_overlap=200)
    sections = _even_sample(splitter.split_text(text), max_sections)
    chain = MAP_PROMPT | get_llm(LLM_MODEL_FAST) | StrOutputParser()
    out = []
    for section in sections:
        out.append(safe_invoke(chain, {"text": section}))
        time.sleep(pause)
    return out


def summarize_text(text: str, style: str = "short", scope: str = "one chapter",
                   max_sections: int | None = None) -> str:
    if not text.strip():
        return "No readable text found for this selection."

    partial = _map(text, max_sections)
    for _ in range(3):                              # extra reduce rounds if still too long
        combined = "\n\n".join(partial)
        if len(combined) <= SECTION_CHARS * 1.5 or len(partial) == 1:
            break
        partial = _map(combined)                    # no sampling when condensing summaries

    chain = REDUCE_PROMPT | get_llm() | StrOutputParser()
    return safe_invoke(chain, {"scope": scope, "style": STYLES[style],
                               "summaries": "\n\n".join(partial)}).strip()


def summarize_chapter(pages, chapter: dict, style: str = "short",
                      max_sections: int | None = None) -> str:
    return summarize_text(chapter_text(pages, chapter), style=style,
                          max_sections=max_sections)


def summarize_book(pages, chapters: list[dict], progress=None,
                   max_sections: int | None = SUMMARY_FAST_SECTIONS) -> dict:
    per_chapter = []
    for i, ch in enumerate(chapters):
        s = summarize_chapter(pages, ch, style="short", max_sections=max_sections)
        per_chapter.append({"title": ch["title"], "start": ch["start"],
                            "end": ch["end"], "summary": s})
        if progress:
            progress(i + 1, len(chapters))
    joined = "\n\n".join(f"{c['title']}:\n{c['summary']}" for c in per_chapter)
    chain = REDUCE_PROMPT | get_llm() | StrOutputParser()
    overview = safe_invoke(chain, {"scope": "all chapters of a book",
                                   "style": STYLES["book"], "summaries": joined})
    return {"overview": overview.strip(), "chapters": per_chapter}


def estimate_calls(pages, chapters: list[dict], max_sections: int | None = None,
                   book: bool = False) -> int:
    """Rough number of LLM calls, from character counts (fast, no splitting)."""
    total = 0
    for ch in chapters:
        chars = sum(len(p.page_content) for p in pages
                    if ch["start"] <= p.metadata["page"] <= ch["end"])
        sections = max(1, -(-chars // SECTION_CHARS))
        if max_sections:
            sections = min(sections, max_sections)
        total += sections + 1                        # map calls + one reduce
    return total + (1 if book else 0)