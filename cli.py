import sys
from src.loader import load_pdf, file_hash
from src.chapters import detect_chapters
from src.vectorstore import build_or_load
from src.qa import answer_question
from src.summarizer import summarize_chapter, summarize_book
from src.quiz import generate_quiz, grade_quiz


def pick_chapter(chapters):
    for c in chapters:
        print(f"  {c['id']}. {c['title']} (pages {c['start']} to {c['end']})")
    return chapters[int(input("Chapter number: ")) - 1]


def run_quiz(pages, chapters):
    ch = pick_chapter(chapters)
    quiz = generate_quiz(pages, ch, n=5)
    answers = []
    for i, q in enumerate(quiz, 1):
        print(f"\nQ{i}. {q['question']}")
        for j, o in enumerate(q["options"]):
            print(f"  {'ABCD'[j]}) {o}")
        pick = input("Your answer (A/B/C/D, Enter to skip): ").strip().upper()
        answers.append("ABCD".index(pick) if pick in list("ABCD") else None)
    report = grade_quiz(quiz, answers)
    print(f"\nScore: {report['score']}/{report['total']} ({report['percentage']}%) - {report['grade']}")
    for r in report["results"]:
        mark = "correct" if r["correct"] else "wrong"
        print(f"- [{mark}] {r['question']}\n    Right answer: {r['options'][r['correct_index']]}"
              f" (Page {r['page']})\n    {r['explanation']}")


def main(path):
    pages, chapters = load_pdf(path), detect_chapters(path)
    vs = build_or_load(pages, chapters, file_hash(path))
    print(f"Loaded {len(pages)} pages, {len(chapters)} chapters.")

    while True:
        print("\n1) Ask a question  2) Summarize chapter  3) Summarize whole book  4) Quiz  5) Exit")
        choice = input("> ").strip()
        if choice == "1":
            r = answer_question(vs, input("Question: "))
            print("\n" + r["answer"])
            if r["pages"]:
                print("Pages:", r["pages"])
        elif choice == "2":
            print(summarize_chapter(pages, pick_chapter(chapters), style="detailed"))
        elif choice == "3":
            res = summarize_book(pages, chapters, progress=lambda i, n: print(f"  {i}/{n}"))
            print(res["overview"])
        elif choice == "4":
            run_quiz(pages, chapters)
        else:
            break


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sample.pdf")