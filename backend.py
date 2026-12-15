"""
FreshMart OS — Python FastAPI + SQLite Backend
Run with: python backend.py  (or: uvicorn backend:app --reload)
"""

from datetime import datetime, timezone
import hashlib
import json
import math
import os
import sqlite3
from typing import Any, Dict, List

from dotenv import load_dotenv
import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)
DB_PATH = os.path.join(BASE_DIR, "freshmart_os.db")

app = FastAPI(title="FreshMart OS API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS app_kv (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    if conn.execute("SELECT 1 FROM app_kv WHERE key = 'state'").fetchone() is None:
        conn.execute("INSERT INTO app_kv (key, value) VALUES ('state', ?)", (json.dumps({}),))
    conn.commit()
    conn.close()


def read_state() -> Dict[str, Any]:
    conn = get_db()
    row = conn.execute("SELECT value FROM app_kv WHERE key = 'state'").fetchone()
    conn.close()
    return json.loads(row["value"]) if row else {}


def write_state(state: Dict[str, Any]) -> None:
    conn = get_db()
    conn.execute("INSERT OR REPLACE INTO app_kv (key, value) VALUES ('state', ?)", (json.dumps(state),))
    conn.commit()
    conn.close()


init_db()


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "freshmart-os-single.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "framework": "FastAPI", "database": DB_PATH}


@app.get("/api/state")
def get_state():
    return read_state()


@app.put("/api/state")
def save_state(payload: Dict[str, Any]):
    write_state(payload)
    return {"status": "saved"}


@app.get("/api/products")
def get_products():
    return read_state().get("products", [])


@app.post("/api/products", status_code=201)
def add_product(product: Dict[str, Any]):
    state = read_state()
    products = state.setdefault("products", [])
    products.append(product)
    write_state(state)
    return product


@app.delete("/api/products/{prod_id}")
def delete_product(prod_id: str):
    state = read_state()
    products = state.get("products", [])
    new_products = [p for p in products if str(p.get("id")) != prod_id]
    if len(new_products) == len(products):
        raise HTTPException(status_code=404, detail="Product not found")
    state["products"] = new_products
    write_state(state)
    return {"deleted": prod_id}


@app.get("/api/orders")
def get_orders():
    return read_state().get("orders", [])


@app.post("/api/orders", status_code=201)
def add_order(order: Dict[str, Any]):
    state = read_state()
    orders = state.setdefault("orders", [])
    orders.insert(0, order)
    write_state(state)
    return order


@app.get("/api/customers")
def get_customers():
    return read_state().get("customers", [])


@app.get("/api/chat/history")
def get_chat_history():
    conn = get_db()
    row = conn.execute("SELECT value FROM app_kv WHERE key = 'chat_history'").fetchone()
    conn.close()
    return json.loads(row["value"]) if row else []


@app.delete("/api/chat/history")
def clear_chat_history():
    conn = get_db()
    conn.execute("INSERT OR REPLACE INTO app_kv (key, value) VALUES ('chat_history', '[]')")
    conn.commit()
    conn.close()
    return {"status": "cleared"}


DOCS_PATH = os.path.join(BASE_DIR, "freshmart_docs.txt")
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
CHROMA_COLLECTION = "freshmart_docs"
RAG_THRESHOLD = 0.62


def chunk_document(text: str) -> List[str]:
    chunks = []
    for block in text.split("\n\n"):
        for ln in block.splitlines():
            ln = ln.strip()
            if len(ln) > 25:
                chunks.append(ln)
    return chunks


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def embed_text(text: str) -> List[float]:
    api_key = (os.getenv("GEMINI_EMBEDDING_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_EMBEDDING_API_KEY / GEMINI_API_KEY is missing in .env")
    emb_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"
    from google import genai

    client = genai.Client(api_key=api_key)
    res = client.models.embed_content(model=emb_model, contents=text)
    return list(res.embeddings[0].values)


def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
    )


def ensure_rag_index():
    collection = get_chroma_collection()
    if not os.path.exists(DOCS_PATH):
        return collection
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        content = f.read()
    doc_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    conn = get_db()
    hash_row = conn.execute("SELECT value FROM app_kv WHERE key = 'rag_hash'").fetchone()
    if hash_row and hash_row["value"] == doc_hash and collection.count() > 0:
        conn.close()
        return collection
    chunks = chunk_document(content)
    if chunks:
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        embeddings = [embed_text(ch) for ch in chunks]
        collection.upsert(ids=ids, documents=chunks, embeddings=embeddings)
    conn.execute("INSERT OR REPLACE INTO app_kv (key, value) VALUES ('rag_hash', ?)", (doc_hash,))
    conn.commit()
    conn.close()
    return collection


@app.post("/api/chat")
def ai_assistant_chat(req: ChatRequest):
    msg_raw = (req.message or "").strip()
    if not msg_raw:
        return {"reply": "Ask me something about FreshMart OS!"}

    chat_history = get_chat_history()

    def save_and_return(reply_text: str, provider: str = "rag"):
        chat_history.append({"role": "user", "text": msg_raw, "time": datetime.now(timezone.utc).isoformat()})
        chat_history.append({"role": "assistant", "text": reply_text, "time": datetime.now(timezone.utc).isoformat()})
        conn = get_db()
        conn.execute("INSERT OR REPLACE INTO app_kv (key, value) VALUES ('chat_history', ?)", (json.dumps(chat_history[-50:]),))
        conn.commit()
        conn.close()
        return {"reply": reply_text, "provider": provider}

    try:
        collection = ensure_rag_index()
        if collection.count() == 0:
            return save_and_return("Content not found. Please ask me only about FreshMart OS.", provider="rag-no-match")

        query_vec = embed_text(msg_raw)
        res = collection.query(query_embeddings=[query_vec], n_results=1)
        docs = (res.get("documents") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        if not docs or not dists:
            return save_and_return("Content not found. Please ask me only about FreshMart OS.", provider="rag-no-match")

        best_score = 1.0 - float(dists[0])
        top1_chunk = docs[0]

        if best_score < RAG_THRESHOLD:
            return save_and_return("Content not found. Please ask me only about FreshMart OS.", provider="rag-no-match")

        from google import genai

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        recent_turns = "\n".join(
            f"{'User' if h['role'] == 'user' else 'Assistant'}: {h['text']}"
            for h in chat_history[-6:]
        )
        prompt = (
            "You are FreshMart AI Assistant. Answer the user's question ONLY using the CONTEXT below. "
            "If the CONTEXT does not directly answer the question, reply ONLY with: Content not found. Please ask me only about FreshMart OS.\n\n"
            f"CONTEXT (Top 1 Match):\n{top1_chunk}\n\n"
            f"PREVIOUS CONVERSATION:\n{recent_turns or 'None'}\n\n"
            f"USER QUESTION: {msg_raw}"
        )
        response = client.models.generate_content(model=model_name, contents=prompt)
        if response and response.text:
            return save_and_return(response.text.strip(), provider="gemini-rag")
        return save_and_return("Gemini returned an empty response.", provider="gemini-error")
    except Exception as exc:
        return save_and_return(f"RAG/Gemini Error: {exc}", provider="gemini-error")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend:app", host="127.0.0.1", port=8000, reload=True)
