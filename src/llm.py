import time
from langchain_groq import ChatGroq
from src.config import GROQ_API_KEY, LLM_MODEL


def get_llm(model: str | None = None, temperature: float = 0.0) -> ChatGroq:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    return ChatGroq(model=model or LLM_MODEL, temperature=temperature,
                    api_key=GROQ_API_KEY)


def safe_invoke(runnable, inputs, retries: int = 4):
    """Call a chain/LLM and retry if Groq rate-limits us."""
    for attempt in range(retries):
        try:
            return runnable.invoke(inputs)
        except Exception as e:
            text = str(e).lower()
            if "429" in text or "rate" in text:
                time.sleep(3 * (2 ** attempt))   # 3s, 6s, 12s, 24s
                continue
            raise
    raise RuntimeError("Groq rate limit: please wait a minute and try again.")