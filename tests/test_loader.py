from src.loader import load_pdf, file_hash
pages = load_pdf("data/sample.pdf")
print(len(pages), "pages")
print(pages[4].metadata)
print(pages[4].page_content[:500])
print(file_hash("data/sample.pdf")[:12])