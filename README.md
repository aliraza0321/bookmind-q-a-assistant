# 📚 BookMind: Chat with Your Textbook


**BookMind is an AI study assistant for students.** Upload any text-based PDF (a textbook, lecture notes, a research paper), then ask questions, get chapter summaries, and practise with auto-marked quizzes. Answers come **only from your book**, with **page references**. If the answer is not in the book, BookMind says so instead of guessing.

**🔗 Live demo:** coming soon

## Why this project?

Students spend hours scanning a book page by page to find one concept, or reading a whole chapter just to find the main points. General chatbots answer from the internet and can invent facts (hallucinate), which is risky when you are preparing for an exam. BookMind uses **Retrieval-Augmented Generation (RAG)**, so every answer is grounded in the document you uploaded.

## Features

| Feature | What it does |
|---|---|
| **Ask** | Question answering with page numbers, source passages, follow-up questions and an optional chapter filter |
| **Refusal** | Politely declines when the book does not contain the answer, including related topics the book does not cover |
| **Summaries** | Short or detailed summary of a chapter or any page range, plus a whole-book overview. Quick (sampled) or thorough mode, downloadable as Markdown |
| **Quizzes** | Multiple-choice quizzes of **1 to 50 questions** (or short-answer quizzes) for a chapter, a page range, the first 25%, 50% or 75% of the book, or the whole book. The app marks the quiz, explains every answer with a page reference and lists the pages to revise |
| **Big books** | Streaming upload, page-by-page indexing with a progress bar, crash-safe index, configurable size and page limits |
| **Chapter detection** | Uses the PDF bookmarks, falls back to heading detection, then to page blocks |

## Screenshots

| Ask with sources | Refusal |
|---|---|
| ![Ask](docs/screenshots/ask.png) | ![Refusal](docs/screenshots/refusal.png) |

| Summary | Quiz result |
|---|---|
| ![Summary](docs/screenshots/summary.png) | ![Quiz](docs/screenshots/quiz.png) |

## How it works

```mermaid
flowchart LR
    A[Upload PDF] --> B[Read pages and clean text]
    B --> C[Detect chapters]
    B --> D[Split into overlapping chunks]
    D --> E[Embed chunks]
    E --> F[(ChromaDB)]
    Q[User question] --> R[Rewrite follow-up as standalone question]
    R --> S[Embed question and search ChromaDB]
    F --> S
    S --> G{Close enough?}
    G -- No --> X[Refuse: not in the book]
    G -- Yes --> H[Grounded prompt with retrieved passages]
    H --> I[Groq Llama model]
    I --> J[Answer with page references]
```

### Ingestion
Pages are read through a file handle (the upload is streamed to disk, not copied into memory), cleaned, and split into roughly 1000-character chunks with overlap. Each chunk keeps its **page number and chapter** as metadata and is embedded into a per-book ChromaDB collection (cosine space). Indexing runs in batches of pages with a progress bar. A small marker file is written only after the whole book is indexed, so an interrupted upload is rebuilt instead of being used half-finished.

### Question answering: two layers against hallucination
1. **Retrieval gate:** if the best passages are farther than a distance threshold (calibrated on in-book versus out-of-book questions), the system refuses without calling the LLM.
2. **Grounded prompt:** the LLM must answer only from the retrieved context, cite pages, and reply with a fixed refusal sentence otherwise. Temperature is 0.

Follow-up questions such as "explain that with an example" are rewritten into standalone questions using the recent chat before searching.

### Summaries
Map-reduce: sections of a chapter are summarized independently with a fast model, then combined with a stronger model. A book overview is built from chapter summaries. For long books, **quick mode** samples sections spread evenly across each chapter, and the app shows an estimate of the number of AI calls before running.

### Quizzes
The model returns schema-validated questions (Pydantic) generated only from the selected text. Large quizzes are generated in batches of about 8 questions: the selected pages are split into equal segments so questions are spread across the whole scope, every batch samples random pages (so each quiz is different), and questions are validated, de-duplicated and topped up if some are missing. Options are shuffled in code. MCQs are marked deterministically in Python. Short answers are graded by an LLM examiner against a model answer on a 0 to 5 scale.

## Tech stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain |
| LLM | Llama models served by Groq |
| Embeddings | MiniLM (ONNX, through ChromaDB) |
| Vector database | ChromaDB |
| PDF parsing | pypdf |
| Validation | Pydantic |

## Project structure

```
bookmind-q-a-assistant/
├── app.py                 # Streamlit UI (Ask, Summary, Quiz)
├── cli.py                 # Terminal version for testing
├── requirements.txt
├── .streamlit/config.toml # Upload limit and theme
├── src/
│   ├── config.py          # Models, chunking, thresholds, limits, secrets
│   ├── llm.py             # Groq client with retry on rate limits
│   ├── loader.py          # PDF reading and cleaning
│   ├── chapters.py        # Chapter detection
│   ├── vectorstore.py     # Chunking, embeddings, ChromaDB
│   ├── retriever.py       # Search and refusal gate
│   ├── qa.py              # Grounded answers, follow-up rewriting
│   ├── summarizer.py      # Map-reduce summaries
│   ├── quiz.py            # Quiz generation and grading
│   └── pipeline.py        # Upload processing pipeline
├── scripts/               # Calibration, evaluation, requirements pinning
├── tests/                 # Evaluation questions and results
├── data/sample.pdf        # Small sample book for testing

```

## Run locally

```bash
git clone https://github.com/aliraza0321/bookmind-q-a-assistant.git
cd bookmind-q-a-assistant

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Create a `.env` file in the project root (get a free API key from the Groq console):

```
GROQ_API_KEY=your_key_here
```

Start the app:

```bash
streamlit run app.py
```

Upload a text-based PDF in the sidebar. `data/sample.pdf` is included for a quick test.

## Configuration

| Setting | Default | Where | Purpose |
|---|---|---|---|
| `GROQ_API_KEY` | none | `.env` or Streamlit Secrets | Groq API key |
| `MAX_MB` | 200 | `.env` or Secrets | Largest accepted upload |
| `MAX_PAGES` | 2000 | `.env` or Secrets | Longest accepted book |
| Models, chunk size, `TOP_K`, distance threshold, quiz and summary settings | see file | `src/config.py` | Tuning |

## Evaluation

The system was evaluated on a test set of in-book questions (with expected pages and keywords) and out-of-book questions, including topics related to the book but not covered by it and a prompt-injection attempt. Metrics: answer rate, page hit rate, top-1 page hit, keyword hit rate and refusal rate.

Reproduce it:

```bash
python scripts/run_eval.py
```

The latest results are saved in [`tests/eval_results.md`](tests/eval_results.md). The similarity threshold was chosen from measured distances of in-book versus out-of-book questions (`scripts/calibrate.py`), not guessed.

## Hosted demo notes

- On the free hosting tier the app sleeps when idle; the first visit may take a short while to wake it up.
- Uploaded books and their indexes are temporary and are cleared when the app restarts.
- The demo uses a shared API key with free-tier rate limits, so long summaries and big quizzes can be slow at busy times.

## Limitations

- Works with text-based PDFs only (no OCR for scanned books). Pages without readable text are skipped and flagged.
- Page numbers refer to PDF page positions, which can differ from the numbers printed in the book.
- Tables, equations and images are not understood.
- Quick whole-book summaries are sampled and can miss details. Quizzes are a spread sample of the chosen scope, not an exhaustive test of every page.
- Free-tier API rate limits can slow long summaries and large quizzes.

## Future work

- OCR support for scanned books
- Reranking and hybrid search (BM25 plus vectors)
- Persistent storage and user accounts
- Bring-your-own API key in the sidebar
- Automated evaluation with LLM-as-judge or RAGAS
- Streaming answers and downloadable quizzes

## Author

**Ali Raza**, Computer Science student at FAST National University, Lahore.
GitHub: [aliraza0321](https://github.com/aliraza0321)

## License

Released under the [MIT License](LICENSE).