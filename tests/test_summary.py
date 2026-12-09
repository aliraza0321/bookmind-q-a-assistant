from src.loader import load_pdf
from src.chapters import detect_chapters
from src.summarizer import summarize_chapter, estimate_calls

path = "data/sample.pdf"
pages, chapters = load_pdf(path), detect_chapters(path)
print(estimate_calls(pages, chapters, None, book=True), "calls (thorough)")
print(estimate_calls(pages, chapters, 4, book=True), "calls (fast)")
print(summarize_chapter(pages, chapters[1], max_sections=1)[:400])