from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.rag import chat, clear_session

app = FastAPI(title="typhoid-rag-api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = Field(default="default")


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    session_id: str


class ResetRequest(BaseModel):
    session_id: str = Field(default="default")


class ResetResponse(BaseModel):
    session_id: str
    message: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    try:
        result = chat(req.question, req.session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result


@app.post("/reset", response_model=ResetResponse)
def reset_endpoint(req: ResetRequest):
    clear_session(req.session_id)
    return {"session_id": req.session_id, "message": "Session history cleared."}
