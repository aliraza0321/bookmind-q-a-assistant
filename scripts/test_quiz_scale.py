import math
import sys
import time
from collections import Counter

sys.path.append(".")
from src.loader import load_pdf
from src.quiz import generate_quiz, max_questions

PDF = sys.argv[1] if len(sys.argv) > 1 else "data/sample.pdf"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20

pages = load_pdf(PDF)
total = len(pages)
print(f"{PDF}: {total} pages")

for name, frac in [("first 25%", 0.25), ("first 50%", 0.5),
                   ("first 75%", 0.75), ("whole book", 1.0)]:
    end = max(1, math.ceil(total * frac))
    scope = {"title": name, "start": 1, "end": end}
    n = min(N, max_questions(pages, scope))
    t0 = time.time()
    qs = generate_quiz(pages, scope, n=n)
    secs = time.time() - t0
    pg = [q["page"] for q in qs]
    print(f"{name:11} asked {n:2} got {len(qs):2} in {secs:4.0f}s | "
          f"pages {min(pg)}-{max(pg)} ({len(set(pg))} distinct) | "
          f"correct option positions {dict(Counter(q['correct_index'] for q in qs))}")
    assert all(1 <= p <= end for p in pg), "a question cites a page outside the scope"