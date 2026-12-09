import os
import shutil
import tempfile

from pypdf import PdfReader

from src.chapters import detect_chapters
from src.config import MAX_MB, MAX_PAGES
from src.loader import load_pdf, file_hash
from src.vectorstore import build_or_load


def process_upload(file, filename: str, progress=None) -> dict:
    """file: a Streamlit UploadedFile (or any binary file object).
    progress(stage, done, total) is optional; stage is 'read' or 'index'."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        file.seek(0)
        shutil.copyfileobj(file, tmp, length=1024 * 1024)    # stream to disk, no extra RAM copy
        path = tmp.name

    try:
        with open(path, "rb") as fh:
            n_pages = len(PdfReader(fh).pages)
        if n_pages > MAX_PAGES:
            raise ValueError(f"This PDF has {n_pages} pages. The limit is {MAX_PAGES}.")

        doc_id = file_hash(path)
        read_cb = (lambda a, b: progress("read", a, b)) if progress else None
        index_cb = (lambda a, b: progress("index", a, b)) if progress else None

        pages = load_pdf(path, source_name=filename, progress=read_cb)
        heads = [p.metadata.pop("head", "") for p in pages]
        chapters = detect_chapters(path, heads=heads)
        vs = build_or_load(pages, chapters, doc_id, progress=index_cb)

        empty = sum(1 for p in pages if len(p.page_content) < 30)
        return {
            "doc_id": doc_id,
            "name": filename,
            "pages": pages,
            "chapters": chapters,
            "vs": vs,
            "chunks": vs._collection.count(),
            "empty_pages": empty,
        }
    finally:
        try:
            os.remove(path)
        except OSError:
            pass