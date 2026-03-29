import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


def get_client() -> Groq:
    return Groq(api_key=os.environ["GROQ_API_KEY"])


def build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a single context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[{i}] (from: {chunk['filename']})\n{chunk['content']}")
    return "\n\n".join(parts)


def ask(query: str, chunks: list[dict]) -> str:
    """Send query + retrieved context to Groq and return the answer."""
    client = get_client()
    context = build_context(chunks)

    system_prompt = """You are a helpful assistant for a client management platform.
Answer the user's question using only the provided document context.
If the answer is not in the context, say so clearly — do not make things up.
Be concise and professional."""

    user_prompt = f"""Context:
{context}

Question: {query}"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=1024,
    )

    return response.choices[0].message.content