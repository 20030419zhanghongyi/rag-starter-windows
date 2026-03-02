import os

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from core.ollama_client import OllamaClient
from core.rag_engine import LexingRAGEngine as RAGEngine

app = FastAPI(title="Lexing RAG Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_engine = RAGEngine()
ollama_llm = OllamaClient()
access_token = os.getenv("LEXING_ACCESS_TOKEN", "dev-token")


@app.get("/ask")
async def ask_ai(
    question: str = Query(..., description="Question"),
    token: str = Query(None, description="Access token"),
):
    if token not in (access_token, f"Bearer {access_token}"):
        return JSONResponse(status_code=403, content={"status": "error", "message": "Invalid token"})

    try:
        context = rag_engine.query_context(question)
        answer = ollama_llm.chat_with_rag(question, context)
        return JSONResponse(
            content={
                "status": "success",
                "question": question,
                "answer": answer,
                "has_context": context != "No relevant context found in vector store.",
            }
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": f"Server error: {e}"})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
