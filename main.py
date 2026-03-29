import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from services.document_parser import parse_document, chunk_text
from services.embedder import embed_chunks, embed_text
from services.vector_store import store_chunks, search_chunks, delete_document_chunks
from services.llm import ask

load_dotenv()

app = FastAPI(title="ClientNest RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- request / response models ----------

class AskRequest(BaseModel):
    query: str
    workspace_id: str
    match_count: int = 5


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


class DeleteRequest(BaseModel):
    document_id: str


# ---------- routes ----------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    document_id: str = Form(...),
    workspace_id: str = Form(...),
    client_id: str = Form(""),
    project_id: str = Form(""),
):
    """
    Accept a file upload, parse it, embed the chunks, and store in Supabase.
    Call this right after the frontend uploads the file to Supabase Storage.
    """
    contents = await file.read()

    try:
        text = parse_document(file.filename, contents)
    except ValueError as e:
        raise HTTPException(status_code=415, detail=str(e))

    if not text:
        raise HTTPException(status_code=422, detail="Could not extract text from file")

    chunks = chunk_text(text)
    embeddings = embed_chunks(chunks)

    store_chunks(
        document_id=document_id,
        workspace_id=workspace_id,
        client_id=client_id or None,
        project_id=project_id or None,
        chunks=chunks,
        embeddings=embeddings,
    )

    return {
        "message": "Document indexed successfully",
        "document_id": document_id,
        "chunks_created": len(chunks),
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(body: AskRequest):
    """
    Embed the query, retrieve top-k chunks from Supabase, and return an LLM answer.
    """
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    query_embedding = embed_text(body.query)
    chunks = search_chunks(
        query_embedding=query_embedding,
        workspace_id=body.workspace_id,
        match_count=body.match_count,
    )

    if not chunks:
        return AskResponse(
            answer="No relevant documents found. Please upload and index some documents first.",
            sources=[],
        )

    answer = ask(body.query, chunks)

    sources = [
        {"document_id": c["document_id"], "filename": c["filename"], "similarity": round(c["similarity"], 3)}
        for c in chunks
    ]

    return AskResponse(answer=answer, sources=sources)


@app.delete("/document")
def delete_document(body: DeleteRequest):
    """
    Delete all chunks for a document. Call this when the frontend deletes a document.
    """
    delete_document_chunks(body.document_id)
    return {"message": "Document chunks deleted", "document_id": body.document_id}