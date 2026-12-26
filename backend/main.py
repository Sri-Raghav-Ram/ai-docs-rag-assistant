from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://ai-docs-rag-assistant.vercel.app"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Automatically reads GEMINI_API_KEY from Render's Environment Variables
client = genai.Client()

class AskRequest(BaseModel):
    question: str

@app.post("/ask")
def ask(req: AskRequest):
    prompt = (
        "Explain the following topic clearly, in detail, and in "
        f"easy-to-understand language:\n\n{req.question}"
    )
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
    )
    return {"answer": response.text}
