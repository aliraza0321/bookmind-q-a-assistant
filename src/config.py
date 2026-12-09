import os
from dotenv import load_dotenv
 
load_dotenv()

def _get_groq_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:                                   # running on Streamlit Cloud
        import streamlit as st
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


GROQ_API_KEY = _get_groq_key()

# Models: check the Groq console for currently available model names.
LLM_MODEL_FAST =LLM_MODEL = "openai/gpt-oss-120b"      # quality: answers, quiz


EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 180

# Retrieval
TOP_K = 5
DISTANCE_THRESHOLD = 0.60   # placeholder: you will calibrate it in Step 6

# Storage
CHROMA_DIR = "chroma_db"

# Summaries and quiz sizes (in characters, to stay inside rate limits)
SECTION_CHARS = 6000
QUIZ_CONTEXT_CHARS = 9000

REFUSAL = "I could not find this in the uploaded document."

def get_setting(name: str, default):
    """Read a setting from env/.env or Streamlit secrets, converted to the default's type."""
    value = os.getenv(name)
    if value is None:
        try:
            import streamlit as st
            value = st.secrets.get(name)
        except Exception:
            value = None
    return type(default)(value) if value is not None else default


# Upload limits (change in .env locally, or in Streamlit Secrets on the cloud)
MAX_MB = get_setting("MAX_MB", 200)
MAX_PAGES = get_setting("MAX_PAGES", 2000)

# Summary "fast mode": how many sections to read per chapter
SUMMARY_FAST_SECTIONS = 4        # per chapter, when summarizing the whole book
CHAPTER_FAST_SECTIONS = 8        # when summarizing a single chapter


# ---- Quiz settings ----
MAX_QUESTIONS = 50           # maximum MCQs in one quiz
QUIZ_PER_BATCH = 8           # questions requested per LLM call
QUIZ_MIN_PER_PAGE = 800      # minimum characters of each sampled page (more context per question)
QUIZ_CHARS_PER_QUESTION = 600  # used to limit how many questions a small scope can have
QUIZ_BATCH_PAUSE = 3.0       # seconds between batches (free-tier rate limits)
QUIZ_MODEL = LLM_MODEL       # tip: use LLM_MODEL_FAST if you hit rate limits often