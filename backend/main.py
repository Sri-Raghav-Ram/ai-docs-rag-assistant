import io
import os
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader
from supabase import Client, create_client

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://ai-docs-rag-assistant.vercel.app"],
    allow_methods=["*"],
    allow_headers=["*"],
)

genai_client = genai.Client()
supabase: Client = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_KEY"],
)

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash"


class IngestRequest(BaseModel):
    content: str
    metadata: dict = {}


class AskRequest(BaseModel):
    question: str


def embed_text(text: str, task_type: str) -> list[float]:
    res = genai_client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return res.embeddings[0].values


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages).strip()
    if lower.endswith((".txt", ".md")):
        return raw_bytes.decode("utf-8", errors="replace").strip()
    raise HTTPException(
        status_code=400,
        detail="Unsupported file type. Upload a .txt, .md, or .pdf file.",
    )


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


@app.post("/ingest")
def ingest(req: IngestRequest):
    vector = embed_text(req.content, "RETRIEVAL_DOCUMENT")
    supabase.table("documents").insert(
        {"content": req.content, "metadata": req.metadata, "embedding": vector}
    ).execute()
    return {"status": "inserted"}


@app.post("/ingest-file")
async def ingest_file(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    text = extract_text_from_upload(file.filename or "", raw_bytes)
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in the uploaded file.",
        )

    rows_to_insert = []
    for idx, chunk in enumerate(chunks):
        vector = embed_text(chunk, "RETRIEVAL_DOCUMENT")
        rows_to_insert.append(
            {
                "content": chunk,
                "metadata": {"source": file.filename, "chunk": idx},
                "embedding": vector,
            }
        )

    try:
        supabase.table("documents").insert(rows_to_insert).execute()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "status": "ingested",
        "filename": file.filename,
        "chunks_added": len(rows_to_insert),
    }


@app.post("/ask")
def ask(req: AskRequest):
    query_vec = embed_text(req.question, "RETRIEVAL_QUERY")
    matches = supabase.rpc(
        "match_documents",
        {
            "query_embedding": query_vec,
            "match_threshold": 0.65,
            "match_count": 3,
        },
    ).execute()

    rows = matches.data or []
    if not rows:
        return {
            "answer": "I couldn't find any relevant information in your ingested notes for this question.",
            "sources_used": 0,
        }

    context = "\n\n".join(r["content"] for r in rows)

    prompt = (
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, reply strictly with: "
        "'I couldn't find this in your notes.' Do not use outside knowledge.\n\n"
        f"Context:\n{context}\n\nQuestion:\n{req.question}"
    )

    try:
        response = genai_client.models.generate_content(
            model=CHAT_MODEL,
            contents=prompt,
        )
        return {
            "answer": response.text,
            "sources_used": len(rows),
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
