"""FastAPI server. Serves the voice widget and the /chat endpoint.

Run:
    uvicorn main:app --reload --port 8000
Then open http://localhost:8000
"""
from __future__ import annotations

from typing import List, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import rag

app = FastAPI(title="MF Voice Assistant")

# Allow the widget to be embedded on other sites later.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


class ChatResponse(BaseModel):
    reply: str


@app.get("/health")
def health() -> dict:
    return {"ok": True, "docs_indexed": rag.get_collection().count()}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    history = [m.model_dump() for m in req.messages]
    try:
        reply = rag.answer(history)
    except Exception as e:  # noqa: BLE001
        reply = f"Something went wrong on the server: {e}"
    return ChatResponse(reply=reply)


# Serve the widget (keep this last so /chat and /health take priority).
app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")
