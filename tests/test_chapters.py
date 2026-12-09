from src.chapters import detect_chapters
for c in detect_chapters("data/sample.pdf"):
    print(c)