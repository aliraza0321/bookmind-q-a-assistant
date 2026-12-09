from src.config import TOP_K, DISTANCE_THRESHOLD


def retrieve(vs, question: str, k: int = TOP_K, chapter: str | None = None):
    """Return a list of (Document, distance), best first."""
    kwargs = {"filter": {"chapter": chapter}} if chapter else {}
    return vs.similarity_search_with_score(question, k=k, **kwargs)


def relevant_only(results, threshold: float = DISTANCE_THRESHOLD):
    """Keep only chunks close enough to the question."""
    return [(d, s) for d, s in results if s <= threshold]