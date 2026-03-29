from sentence_transformers import SentenceTransformer
from functools import lru_cache


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load model once and cache it for the lifetime of the process."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(text: str) -> list[float]:
    """Embed a single string — used for query embedding at search time."""
    model = get_model()
    return model.encode(text).tolist()


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """Embed a list of text chunks in one batched call — used at upload time."""
    model = get_model()
    embeddings = model.encode(chunks, batch_size=32, show_progress_bar=False)
    return [e.tolist() for e in embeddings]