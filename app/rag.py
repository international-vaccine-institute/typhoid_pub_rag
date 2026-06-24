import os
from collections import defaultdict
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

from app.prompts import SYSTEM_PROMPT, build_context_block, build_user_message

load_dotenv()

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/vectordb")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
COLLECTION_NAME = "typhoid_docs"
TOP_K = 5
MODEL = "gemini-2.5-flash"
EMBED_MODEL = "gemini-embedding-2"
MAX_HISTORY_TURNS = 10  # keep last N user+assistant pairs per session

_genai_client = genai.Client(api_key=GOOGLE_API_KEY)

# Module-level singletons — initialised lazily so imports don't block startup
_chroma_collection = None
_gemini_model = None

# session_id -> list of {"role": "user"|"model", "parts": [str]}
_conversation_history: dict[str, list[dict]] = defaultdict(list)


def _get_collection():
    global _chroma_collection
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        _chroma_collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _chroma_collection


def _get_gemini():
    global _gemini_model
    if _gemini_model is None:
        _gemini_model = _genai_client.chats
    return _gemini_model


def _embed_query(text: str) -> list[float]:
    result = _genai_client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return result.embeddings[0].values


def _search(query: str) -> list[dict]:
    embedding = _embed_query(query)
    collection = _get_collection()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({"document": doc, "metadata": meta, "distance": dist})
    return hits


def _trim_history(session_id: str) -> None:
    history = _conversation_history[session_id]
    # Each turn = 1 user + 1 model message (2 items)
    max_messages = MAX_HISTORY_TURNS * 2
    if len(history) > max_messages:
        _conversation_history[session_id] = history[-max_messages:]


def chat(query: str, session_id: str = "default") -> dict:
    """
    Run a RAG query for the given session.

    Returns:
        {
            "answer": str,
            "sources": list[dict],
            "session_id": str,
        }
    """
    # 1. Retrieve relevant chunks
    hits = _search(query)

    # 2. Build context block
    context_block = build_context_block(hits)

    # 3. Build user message (query + context)
    user_content = build_user_message(query, context_block)

    # 4. Start chat session with existing history
    history = _conversation_history[session_id]
    chat_session = _genai_client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=2048,
        ),
        history=history,
    )

    # 5. Send message and get response
    response = chat_session.send_message(user_content)
    answer = response.text

    # 6. Update history from the chat session
    _conversation_history[session_id] = chat_session.get_history()
    _trim_history(session_id)

    # 7. Deduplicate sources for the response payload
    seen = set()
    sources = []
    for hit in hits:
        meta = hit["metadata"]
        key = (
            meta.get("title", ""),
            meta.get("authors", meta.get("first_author", "")),
            meta.get("year", ""),
        )
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "title": key[0] or "Unknown",
                    "authors": key[1] or "Unknown",
                    "year": key[2] or "n.d.",
                    "source_file": meta.get("source_file", ""),
                }
            )

    return {"answer": answer, "sources": sources, "session_id": session_id}


def clear_session(session_id: str) -> None:
    """Remove conversation history for a session."""
    _conversation_history.pop(session_id, None)


def list_sessions() -> list[str]:
    return list(_conversation_history.keys())
