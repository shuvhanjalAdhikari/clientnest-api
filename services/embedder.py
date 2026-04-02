import os
import requests
from dotenv import load_dotenv

load_dotenv()

HF_API_URL = "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"


def get_headers() -> dict:
    token = os.environ.get("HF_TOKEN", "")
    return {"Authorization": f"Bearer {token}"}


def embed_text(text: str) -> list[float]:
    """Embed a single string — used for query embedding at search time."""
    response = requests.post(
        HF_API_URL,
        headers=get_headers(),
        json={"inputs": text, "options": {"wait_for_model": True}},
    )
    response.raise_for_status()
    return response.json()


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """Embed a list of text chunks — used at upload time."""
    response = requests.post(
        HF_API_URL,
        headers=get_headers(),
        json={"inputs": chunks, "options": {"wait_for_model": True}},
    )
    response.raise_for_status()
    return response.json()