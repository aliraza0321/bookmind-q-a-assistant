import os
from functools import lru_cache
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import (EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, CHROMA_DIR)
from src.chapters import chapter_for_page
from langchain_core.embeddings import Embeddings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

class ChromaMiniLM(Embeddings):
    """Same MiniLM model, loaded through ChromaDB (avoids Hugging Face rate limits)."""

    def __init__(self):
        self.fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts):
        return [[float(x) for x in v] for v in self.fn(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]

@lru_cache(maxsize=1)
def get_embeddings():
    # Loaded once per process; the first run downloads the model (~90 MB).
    return  ChromaMiniLM()


def _open_store(doc_id: str) -> Chroma:
    return Chroma(
        collection_name=f"book_{doc_id[:16]}",
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )






def _done_marker(doc_id: str) -> str:
    return os.path.join(CHROMA_DIR, f"{doc_id[:16]}.done")


def build_or_load(pages, chapters, doc_id: str, progress=None) -> Chroma:
    os.makedirs(CHROMA_DIR, exist_ok=True)
    marker = _done_marker(doc_id)
    vs = _open_store(doc_id)

    if os.path.exists(marker) and vs._collection.count() > 0:
        return vs                                   # fully indexed earlier

    if vs._collection.count() > 0:                  # unfinished earlier attempt: start clean
        vs.delete_collection()
        vs = _open_store(doc_id)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    PAGES_PER_BATCH = 40
    total = len(pages)
    for start in range(0, total, PAGES_PER_BATCH):
        group = pages[start:start + PAGES_PER_BATCH]
        chunks = splitter.split_documents(group)
        for c in chunks:
            c.metadata.pop("head", None)
            c.metadata["chapter"] = chapter_for_page(c.metadata["page"], chapters)
        chunks = [c for c in chunks if len(c.page_content.strip()) > 30]
        for i in range(0, len(chunks), 100):
            vs.add_documents(chunks[i:i + 100])
        if progress:
            progress(min(start + PAGES_PER_BATCH, total), total)

    with open(marker, "w") as f:
        f.write("ok")
    return vs