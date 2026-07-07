"""RAG core: embeddings, the vector store, retrieval, and the Gemini call."""
from __future__ import annotations

from functools import lru_cache
from typing import List

import chromadb
from google import genai
from google.genai import types

import config
from prompts import SYSTEM_PROMPT


# --- Gemini client (created once) ---
@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    return genai.Client(api_key=config.require_api_key())


# --- Vector store (created once) ---
@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return client.get_or_create_collection(config.COLLECTION_NAME)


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


def retrieve(query: str) -> List[str]:
    """Return the most relevant document chunks for a question."""
    collection = get_collection()
    if collection.count() == 0:
        return []
    q_vec = embed_texts([query], is_query=True)[0]
    res = collection.query(query_embeddings=[q_vec], n_results=config.TOP_K)
    docs = res.get("documents") or [[]]
    return docs[0]


def _build_contents(history: List[dict], context_chunks: List[str]) -> list:
    """Assemble the conversation for Gemini, injecting retrieved context into
    the latest user turn."""
    contents = []
    for i, msg in enumerate(history):
        role = "model" if msg["role"] == "assistant" else "user"
        text = msg["content"]
        # Attach context to the final user message only.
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
        ),
    )
    return (resp.text or "Sorry, I didn't catch that. Could you say it again?").strip()
