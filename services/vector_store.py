import os
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()


def get_supabase() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_KEY"]
    return create_client(url, key)


def store_chunks(
    document_id: str,
    workspace_id: str,
    client_id: str | None,
    project_id: str | None,
    chunks: list[str],
    embeddings: list[list[float]],
) -> None:
    """Insert all chunks for a document in one batch then mark it indexed."""
    supabase = get_supabase()

    # Delete any existing chunks for this document before inserting
    # This prevents duplicates if the same document is indexed more than once
    supabase.table("document_chunks").delete().eq("document_id", document_id).execute()

    rows = [
        {
            "document_id": document_id,
            "workspace_id": workspace_id,
            "client_id": client_id,
            "project_id": project_id,
            "content": chunk,
            "embedding": embedding,
            "chunk_index": i,
        }
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]

    supabase.table("document_chunks").insert(rows).execute()
    supabase.rpc("mark_document_indexed", {"doc_id": document_id}).execute()


def search_chunks(
    query_embedding: list[float],
    workspace_id: str,
    match_count: int = 5,
) -> list[dict]:
    """Return the top-k most similar chunks for a query embedding."""
    supabase = get_supabase()

    result = supabase.rpc(
        "match_document_chunks",
        {
            "query_embedding": query_embedding,
            "match_count": match_count,
            "filter_workspace": workspace_id,
        },
    ).execute()

    return result.data or []


def delete_document_chunks(document_id: str) -> None:
    """Remove all chunks when a document is deleted from the frontend."""
    supabase = get_supabase()
    supabase.table("document_chunks").delete().eq("document_id", document_id).execute()