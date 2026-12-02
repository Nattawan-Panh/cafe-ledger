"""Expense Database (SQLite) — เก็บรายการสินค้า วันที่ จำนวนเงิน หมวดหมู่ที่ผู้ใช้ยืนยัน
รวมถึงหมวดที่โมเดลทำนายไว้ เพื่อใช้วัดความแม่นยำในการใช้งานจริง (Proposal 3.3)
"""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS expenses (
    id                  TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    amount              REAL NOT NULL CHECK (amount > 0),
    date                TEXT NOT NULL,              -- YYYY-MM-DD
    category            TEXT NOT NULL,              -- หมวดที่ผู้ใช้ยืนยัน
    merchant            TEXT NOT NULL DEFAULT '',
    predicted_category  TEXT,                       -- หมวดที่ LSTM ทำนาย (ถ้ามี)
    confidence          REAL,
    source              TEXT NOT NULL DEFAULT 'manual',  -- manual | ocr
    receipt_id          TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_expenses_date ON expenses(date);
CREATE INDEX IF NOT EXISTS idx_expenses_category ON expenses(category);
"""

FIELDS = ["id", "name", "amount", "date", "category", "merchant", "predicted_category",
          "confidence", "source", "receipt_id", "created_at", "updated_at"]


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect() as c:
        c.executescript(SCHEMA)


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def list_expenses(q: str = "", category: str = "", month: str = "", limit: int | None = None) -> list[dict]:
    sql, args = "SELECT * FROM expenses WHERE 1=1", []
    if q:
        sql += " AND (lower(name) LIKE ? OR lower(merchant) LIKE ?)"
        like = f"%{q.lower()}%"
        args += [like, like]
    if category:
        sql += " AND category = ?"
        args.append(category)
    if month:
        sql += " AND substr(date,1,7) = ?"
        args.append(month)
    sql += " ORDER BY date DESC, created_at DESC"
    if limit:
        sql += " LIMIT ?"
        args.append(int(limit))
    with connect() as c:
        return [dict(r) for r in c.execute(sql, args)]


def get_expense(expense_id: str) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM expenses WHERE id = ?", (expense_id,)).fetchone()
        return dict(r) if r else None


def insert_many(items: list[dict]) -> list[dict]:
    now = _now()
    rows = []
    for it in items:
        row = {f: it.get(f) for f in FIELDS}
        row["id"] = row["id"] or uuid.uuid4().hex
        row["merchant"] = row["merchant"] or ""
        row["source"] = row["source"] or "manual"
        row["created_at"] = row["updated_at"] = now
        rows.append(row)
    with connect() as c:
        c.executemany(f"INSERT INTO expenses ({','.join(FIELDS)}) VALUES ({','.join('?' * len(FIELDS))})",
                      [[r[f] for f in FIELDS] for r in rows])
    return rows


def update_expense(expense_id: str, data: dict) -> dict | None:
    allowed = ["name", "amount", "date", "category", "merchant"]
    sets = {k: data[k] for k in allowed if k in data}
    if not sets:
        return get_expense(expense_id)
    sets["updated_at"] = _now()
    with connect() as c:
        cur = c.execute(f"UPDATE expenses SET {', '.join(f'{k} = ?' for k in sets)} WHERE id = ?",
                        [*sets.values(), expense_id])
        if cur.rowcount == 0:
            return None
    return get_expense(expense_id)


def delete_expense(expense_id: str) -> bool:
    with connect() as c:
        return c.execute("DELETE FROM expenses WHERE id = ?", (expense_id,)).rowcount > 0


def prediction_agreement() -> dict:
    """เทียบหมวดที่โมเดลทำนาย vs หมวดที่ผู้ใช้ยืนยันจริง"""
    with connect() as c:
        r = c.execute("""SELECT COUNT(*) AS n, SUM(predicted_category = category) AS agree
                         FROM expenses WHERE predicted_category IS NOT NULL""").fetchone()
    n, agree = r["n"] or 0, r["agree"] or 0
    return {"predicted_items": n, "accepted_without_change": agree, "agreement_rate": (agree / n) if n else None}
