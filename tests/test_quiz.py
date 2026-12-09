from src.loader import load_pdf
from src.chapters import detect_chapters
from src.quiz import generate_quiz, grade_quiz

path = "data/sample.pdf"
pages, chapters = load_pdf(path), detect_chapters(path)
quiz = generate_quiz(pages, chapters[0], n=3)

for i, q in enumerate(quiz, 1):
    print(f"\nQ{i}. {q['question']}  (Page {q['page']})")
    for j, o in enumerate(q["options"]):
        print(f"  {'ABCD'[j]}) {o}")

fake_answers = [q["correct_index"] for q in quiz[:-1]] + [None]   # last one skipped
report = grade_quiz(quiz, fake_answers)
print(report["score"], "/", report["total"], report["percentage"], report["grade"])