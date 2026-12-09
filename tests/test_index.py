from src.loader import load_pdf, file_hash
from src.chapters import detect_chapters
from src.vectorstore import build_or_load

path = "data/sample.pdf"
pages = load_pdf(path)
chapters = detect_chapters(path)
vs = build_or_load(pages, chapters, file_hash(path))
print("chunks stored:", vs._collection.count())

for d, s in vs.similarity_search_with_score("what is this book about", k=3):
    print(round(s, 3), d.metadata, d.page_content[:120].replace("\n", " "))