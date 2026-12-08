"""
FreshMart OS — Python FastAPI + SQLite Backend
Run with: python backend.py  (or: uvicorn backend:app --reload)
"""

import json
import os
import sqlite3
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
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


@app.post("/api/chat")
def ai_assistant_chat(req: ChatRequest):
    msg = (req.message or "").strip().lower()
    if not msg:
        return {"reply": "Ask me about FreshMart products, low stock, orders, or customers!"}

    state = read_state()
    products = state.get("products", [])
    orders = state.get("orders", [])
    customers = state.get("customers", [])

    if any(k in msg for k in ["low stock", "out of stock", "shortage", "stock"]):
        low = [f"{p.get('name')} ({p.get('stock', 0)} left)" for p in products if p.get("stock", 0) <= p.get("minStock", 10)]
        return {"reply": "Low/Out of stock: " + ", ".join(low) if low else "All products are well stocked!"}

    if any(k in msg for k in ["order", "sale", "revenue", "total"]):
        total_rev = sum(float(o.get("total", 0)) for o in orders)
        return {"reply": f"Total Orders: {len(orders)} | Total Revenue: ₹{total_rev:,.2f}"}

    if any(k in msg for k in ["customer", "member"]):
        return {"reply": f"Total Customers: {len(customers)}"}

    matches = [p for p in products if msg in str(p.get("name", "")).lower() or msg in str(p.get("category", "")).lower()]
    if matches:
        lines = [f"• {p.get('name')} — Stock: {p.get('stock', 0)}, Price: ₹{p.get('price', 0)}" for p in matches[:5]]
        return {"reply": "Found:\n" + "\n".join(lines)}

    return {
        "reply": (
            f"I'm your FreshMart AI Assistant! You have {len(products)} products, "
            f"{len(orders)} orders, and {len(customers)} customers.\n"
            "Try asking about 'low stock', 'orders', 'customers', or a product name."
        )
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend:app", host="127.0.0.1", port=8000, reload=True)
