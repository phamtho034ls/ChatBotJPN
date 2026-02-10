from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.chatbot.bot import ChatBot
from src.utils.config import load_config

app = FastAPI(title="ChatBot API", version="1.0.0")

# Load chatbot
config = load_config("configs/chatbot.yaml")
chatbot = ChatBot(config)

class QueryRequest(BaseModel):
    question: str
    session_id: str = "default"

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict] = []

@app.post("/chat", response_model=QueryResponse)
async def chat(request: QueryRequest):
    try:
        result = chatbot.query(
            question=request.question,
            session_id=request.session_id
        )
        return QueryResponse(
            answer=result["answer"],
            sources=result.get("sources", [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok"}