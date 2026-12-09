import hashlib
import re
from langchain_core.documents import Document
from pypdf import PdfReader


class ScannedPDFError(Exception):
    pass


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(\w)", r"\1", text)            # join hyphenated line breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)       # single newline -> space
    text = re.sub(r"[ \t]+", " ", text)                # collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)             # collapse blank lines
    return text.strip()


def load_pdf(path: str, source_name: str | None = None, progress=None) -> list[Document]:
    name = source_name or path.split("\\")[-1].split("/")[-1]
    pages: list[Document] = []

    with open(path, "rb") as fh:
        reader = PdfReader(fh)
        total = len(reader.pages)
        for i, page in enumerate(reader.pages):
            try:
                raw = page.extract_text() or ""
            except Exception:
                raw = ""                      # a broken page must not stop the whole book
            pages.append(Document(
                page_content=clean_text(raw),
                metadata={"page": i + 1, "source": name,
                          "head": "\n".join(raw.splitlines()[:6])},
            ))
            if progress and (i % 10 == 0 or i == total - 1):
                progress(i + 1, total)

    total_chars = sum(len(p.page_content) for p in pages)
    if not pages or total_chars / len(pages) < 50:
        raise ScannedPDFError(
            "This PDF looks scanned (no readable text). Please upload a text-based PDF."
        )
    return pages