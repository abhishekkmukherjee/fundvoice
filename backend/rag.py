"""RAG core: embeddings, a lightweight local vector store, retrieval, and the
Gemini call.

The vector store is just a pickle file holding a NumPy matrix of embeddings plus
the matching text chunks. For a few dozen documents this is fast, dependency-light,
and needs no database or C++ build tools. Swap in a real vector DB later if you
scale to thousands of documents.
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from typing import List, Optional

import numpy as np
from google import genai
from google.genai import types

import config
from prompts import SYSTEM_PROMPT


# --- Gemini client (created once) ---
@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    return genai.Client(api_key=config.require_api_key())


def embed_texts(texts: List[str], *, is_query: bool) -> List[List[float]]:
    """Turn text into vectors. Documents and queries use different task types
    so retrieval quality is better."""
    task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
    resp = get_client().models.embed_content(
        model=config.EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task),
    )
    return [e.values for e in resp.embeddings]


# --- Local vector store (pickle: {embeddings, documents, sources}) ---
def save_store(embeddings: List[List[float]], documents: List[str], sources: List[str]) -> None:
    config.VECTOR_DIR.mkdir(exist_ok=True)
    data = {
        "embeddings": np.asarray(embeddings, dtype="float32"),
        "documents": documents,
        "sources": sources,
    }
    with open(config.STORE_PATH, "wb") as f:
        pickle.dump(data, f)


def _load_store() -> Optional[dict]:
    if not config.STORE_PATH.exists():
        return None
    with open(config.STORE_PATH, "rb") as f:
        return pickle.load(f)


def store_count() -> int:
    store = _load_store()
    return 0 if store is None else len(store["documents"])


def retrieve(query: str) -> List[str]:
    """Return the most relevant document chunks for a question (cosine similarity)."""
    store = _load_store()
    if not store or len(store["documents"]) == 0:
        return []

    q = np.asarray(embed_texts([query], is_query=True)[0], dtype="float32")
    matrix = store["embeddings"]                      # (N, D)
    q_norm = q / (np.linalg.norm(q) + 1e-9)
    m_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)
    sims = m_norm @ q_norm                            # (N,)
    top_idx = np.argsort(-sims)[: config.TOP_K]
    return [store["documents"][i] for i in top_idx]


def transcribe(audio_bytes: bytes, mime_type: str) -> str:
    """Speech-to-text via Gemini (works on any network, unlike the browser's
    built-in recognition which needs Google's speech service)."""
    resp = get_client().models.generate_content(
        model=config.CHAT_MODEL,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            "Transcribe this audio to plain text. Return ONLY the exact words "
            "spoken, with no extra commentary. If there is no clear speech, return "
            "an empty string.",
        ],
        config=types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=1024,
            thinking_config=types.ThinkingConfig(thinking_budget=0),  # speed
        ),
    )
    return (resp.text or "").strip()


def _build_contents(history: List[dict], context_chunks: List[str]) -> list:
    """Assemble the conversation for Gemini, injecting retrieved context into
    the latest user turn."""
    contents = []
    for i, msg in enumerate(history):
        role = "model" if msg["role"] == "assistant" else "user"
        text = msg["content"]
        is_last_user = (i == len(history) - 1) and role == "user"
        if is_last_user and context_chunks:
            joined = "\n\n---\n\n".join(context_chunks)
            text = (
                f"CONTEXT from company documents:\n{joined}\n\n"
                f"Visitor's question: {msg['content']}"
            )
        contents.append({"role": role, "parts": [{"text": text}]})
    return contents


def answer(history: List[dict]) -> str:
    """history: list of {role: 'user'|'assistant', content: str}. Returns reply text."""
    if not history:
        return "Hi! Ask me anything about mutual funds."

    last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    context_chunks = retrieve(last_user) if last_user else []

    resp = get_client().models.generate_content(
        model=config.CHAT_MODEL,
        contents=_build_contents(history, context_chunks),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
            max_output_tokens=400,
            # Turn off internal "thinking" — big speedup for short voice replies,
            # and no longer eats the output budget, so answers stay complete.
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return (resp.text or "Sorry, I didn't catch that. Could you say it again?").strip()
