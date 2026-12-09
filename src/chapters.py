import re
from pypdf import PdfReader

HEADING = re.compile(r"^\s*(chapter|unit|lesson|module)\s+(\d+|[ivxlc]+)\b.*", re.I)


def _flatten_outline(reader, outline, level=0, out=None):
    out = [] if out is None else out
    for item in outline:
        if isinstance(item, list):
            _flatten_outline(reader, item, level + 1, out)
        else:
            try:
                page = reader.get_destination_page_number(item) + 1
            except Exception:
                continue
            out.append({"title": str(item.title).strip(), "page": page, "level": level})
    return out


def _from_outline(reader):
    items = _flatten_outline(reader, reader.outline)
    top = [i for i in items if i["level"] == 0]
    return top if len(top) >= 3 else []

 
def _to_ranges(starts, total_pages):
    starts = sorted({s["page"]: s for s in starts}.values(), key=lambda s: s["page"])
    chapters = []
    for i, s in enumerate(starts):
        end = starts[i + 1]["page"] - 1 if i + 1 < len(starts) else total_pages
        if end >= s["page"]:
            chapters.append({"id": len(chapters) + 1, "title": s["title"],
                             "start": s["page"], "end": end})
    return chapters


def _from_regex(reader, heads=None):
    found = []
    for idx in range(len(reader.pages)):
        if heads is not None:
            text = heads[idx]                      # reuse text captured by the loader
        else:
            try:
                text = reader.pages[idx].extract_text() or ""
            except Exception:
                text = ""
        for line in text.splitlines()[:6]:
            if HEADING.match(line):
                found.append({"title": line.strip()[:80], "page": idx + 1, "level": 0})
                break
    return found if len(found) >= 3 else []

def detect_chapters(path: str, block: int = 20, heads=None) -> list[dict]:
    with open(path, "rb") as fh:
        reader = PdfReader(fh)
        total = len(reader.pages)
        starts = _from_outline(reader) or _from_regex(reader, heads)

    if starts:
        chapters = _to_ranges(starts, total)
        if chapters:
            return chapters

    # fallback: fixed page blocks, but never more than about 40 blocks
    block = max(block, -(-total // 40))
    return [{"id": n + 1, "title": f"Pages {s} to {min(s + block - 1, total)}",
             "start": s, "end": min(s + block - 1, total)}
            for n, s in enumerate(range(1, total + 1, block))]
def chapter_for_page(page: int, chapters: list[dict]) -> str:
    for c in chapters:
        if c["start"] <= page <= c["end"]:
            return c["title"]
    return "Front matter"