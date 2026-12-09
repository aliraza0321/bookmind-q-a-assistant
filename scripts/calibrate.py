import sys
sys.path.append(".")
from src.loader import load_pdf, file_hash
from src.chapters import detect_chapters
from src.vectorstore import build_or_load
from src.retriever import retrieve

PATH = "data/sample.pdf"
IN_BOOK = [
    "Write 8 questions that are really answered in your PDF",
]
OUT_BOOK = [
    "Who won the football world cup?",
    "How do I bake a chocolate cake?",
    "What is the capital of Japan?",
    "Explain how a car engine works",
    "What is the price of Bitcoin?",
    "Write a poem about the moon",
]

pages = load_pdf(PATH)
vs = build_or_load(pages, detect_chapters(PATH), file_hash(PATH))

def best(q):
    r = retrieve(vs, q, k=3)
    return round(r[0][1], 3) if r else None

print("IN-BOOK (best distance):")
for q in IN_BOOK:
    print(" ", best(q), "|", q)
print("OUT-OF-BOOK (best distance):")
for q in OUT_BOOK:
    print(" ", best(q), "|", q)