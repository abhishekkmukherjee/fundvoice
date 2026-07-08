"""FastAPI server. Serves the voice widget and the /chat endpoint.

Run:
    uvicorn main:app --reload --port 8000
Then open http://localhost:8000
"""
from __future__ import annotations

from typing import List, Literal

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import rag

app = FastAPI(title="FundVoice")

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
    return {"ok": True, "docs_indexed": rag.store_count()}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)) -> dict:
    """Receive a recorded audio clip and return the transcribed text."""
    data = await audio.read()
    if not data:
        return {"text": ""}
    # Strip any ";codecs=..." suffix; Gemini wants a bare MIME type.
    mime = (audio.content_type or "audio/wav").split(";")[0].strip()
    try:
        text = rag.transcribe(data, mime)
    except Exception as e:  # noqa: BLE001
        return {"text": "", "error": str(e)}
    return {"text": text}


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
