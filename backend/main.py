import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel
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


@app.post("/ingest")
def ingest(req: IngestRequest):
    vector = embed_text(req.content, "RETRIEVAL_DOCUMENT")
    supabase.table("documents").insert(
        {"content": req.content, "metadata": req.metadata, "embedding": vector}
    ).execute()
    return {"status": "inserted"}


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
