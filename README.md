# ai-docs-rag-assistant
# AI Docs RAG Assistant

A RAG-based Q&A assistant built with a static HTML/JS frontend (Vercel), FastAPI backend (Render), Supabase `pgvector`, and Google Gemini.

## Live Demo Notes
- **Cold starts:** The backend runs on Render's free tier, so the first request after idle time can take ~1–2 minutes to wake up.
- **Grounded retrieval:** `match_documents` uses a `0.65` similarity threshold so off-topic questions return `sources_used: 0` instead of counting unrelated notes.
