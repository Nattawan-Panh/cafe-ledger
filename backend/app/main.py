"""Café Ledger API — FastAPI

รัน:  uvicorn backend.app.main:app --reload   (จากโฟลเดอร์รากของโปรเจกต์)
เปิด: http://127.0.0.1:8000      เอกสาร API: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import base64
import logging
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from collections import defaultdict
from datetime import date as Date
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from ml.categories import CATEGORIES, CATEGORY_NAMES

from . import db, ocr
from .classifier import classifier
from .config import FRONTEND_DIR, MAX_UPLOAD_BYTES
from .receipt_parser import parse_receipt

@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    if os.getenv("CAFE_SEED_DEMO") == "1":
        from backend.seed_demo import seed_if_empty
        seed_if_empty()
    classifier.load()
    yield


log = logging.getLogger("cafe_ledger")

app = FastAPI(title="Café Ledger API", version="1.0.0", lifespan=lifespan,
              description="ระบบจัดการและจำแนกค่าใช้จ่ายอัจฉริยะสำหรับคาเฟ่ขนมหวาน")
# ---------- รหัสผ่านเข้าใช้งาน (เปิดเมื่อกำหนดตัวแปร CAFE_PASSWORD) ----------
APP_USER = os.getenv("CAFE_USER", "cafe")
APP_PASSWORD = os.getenv("CAFE_PASSWORD", "")


def _authorized(header: str) -> bool:
    if not header.startswith("Basic "):
        return False
    try:
        user, _, pwd = base64.b64decode(header[6:]).decode("utf-8").partition(":")
    except (ValueError, UnicodeDecodeError):
        return False
    return secrets.compare_digest(user.encode(), APP_USER.encode()) and \
        secrets.compare_digest(pwd.encode(), APP_PASSWORD.encode())


@app.middleware("http")
async def require_password(request: Request, call_next):
    if APP_PASSWORD and request.url.path != "/api/health" and \
            not _authorized(request.headers.get("authorization", "")):
        return Response("กรุณาเข้าสู่ระบบ", status_code=401, media_type="text/plain; charset=utf-8",
                        headers={"WWW-Authenticate": 'Basic realm="Cafe Ledger", charset="UTF-8"'})
    return await call_next(request)


app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["*"], allow_headers=["*"])


# ---------- schemas ----------
class ExpenseIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    amount: float = Field(gt=0, le=10_000_000)
    date: Date
    category: str
    merchant: str = Field(default="", max_length=120)
    predicted_category: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    source: Literal["manual", "ocr"] = "manual"

    @field_validator("name", "merchant")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    @field_validator("category")
    @classmethod
    def _cat(cls, v: str) -> str:
        if v not in CATEGORY_NAMES:
            raise ValueError("หมวดหมู่ไม่ถูกต้อง")
        return v

    @field_validator("predicted_category")
    @classmethod
    def _pcat(cls, v):
        if v is not None and v not in CATEGORY_NAMES:
            raise ValueError("หมวดหมู่ที่ทำนายไม่ถูกต้อง")
        return v


class ExpenseUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    amount: float | None = Field(default=None, gt=0, le=10_000_000)
    date: Date | None = None
    category: str | None = None
    merchant: str | None = Field(default=None, max_length=120)

    @field_validator("category")
    @classmethod
    def _cat(cls, v):
        if v is not None and v not in CATEGORY_NAMES:
            raise ValueError("หมวดหมู่ไม่ถูกต้อง")
        return v


class BulkIn(BaseModel):
    items: list[ExpenseIn] = Field(min_length=1, max_length=200)


class PredictIn(BaseModel):
    names: list[str] = Field(min_length=1, max_length=200)


class ParseTextIn(BaseModel):
    text: str = Field(min_length=1, max_length=50_000)


def _to_row(e: ExpenseIn, receipt_id: str | None = None) -> dict:
    d = e.model_dump()
    d["date"] = e.date.isoformat()
    d["receipt_id"] = receipt_id
    return d


# ---------- system ----------
@app.get("/api/health")
def health():
    return {"status": "ok", "model": {"ready": classifier.ready, "error": classifier.error,
                                      "optimizer": classifier.optimizer},
            "ocr": ocr.available()}


@app.get("/api/categories")
def categories():
    return CATEGORIES


# ---------- step 1-3: upload + OCR + extract ----------
@app.post("/api/ocr")
async def ocr_receipt(file: UploadFile = File(...)):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "ไม่พบไฟล์ภาพ")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "ไฟล์ต้องไม่เกิน 8 MB")
    status = ocr.available()
    if not status["ready"]:
        log.error("OCR not available: %s", status["error"])
        raise HTTPException(503, "ระบบอ่านใบเสร็จไม่พร้อมใช้งานขณะนี้ กรุณากรอกรายการเอง")
    try:
        text = await run_in_threadpool(ocr.read_text, data)
    except ocr.OCRError as e:
        raise HTTPException(422, str(e)) from e
    return {"raw_text": text, **parse_receipt(text)}


@app.post("/api/parse-text")
def parse_text(body: ParseTextIn):
    """แยกข้อมูลจากข้อความที่ได้จาก OCR ภายนอก (เช่นไฟล์ข้อความของชุดข้อมูล SROIE)"""
    return {"raw_text": body.text, **parse_receipt(body.text)}


# ---------- step 4: classify ----------
@app.post("/api/predict")
def predict(body: PredictIn):
    if not classifier.ready:
        log.error("Classifier not ready: %s", classifier.error)
        raise HTTPException(503, "ระบบแนะนำหมวดหมู่ไม่พร้อมใช้งานขณะนี้ กรุณาเลือกหมวดหมู่เอง")
    names = [n.strip()[:120] for n in body.names]
    if any(not n for n in names):
        raise HTTPException(400, "ชื่อสินค้าต้องไม่ว่าง")
    return {"results": classifier.predict(names)}


# ---------- step 5: expenses ----------
@app.get("/api/expenses")
def list_expenses(q: str = Query("", max_length=120), category: str = "",
                  month: str = Query("", pattern=r"^(\d{4}-\d{2})?$"), limit: int | None = Query(None, ge=1, le=5000)):
    return db.list_expenses(q.strip(), category, month, limit)


@app.post("/api/expenses", status_code=201)
def create_expense(body: ExpenseIn):
    return db.insert_many([_to_row(body)])[0]


@app.post("/api/expenses/bulk", status_code=201)
def create_bulk(body: BulkIn):
    rid = uuid.uuid4().hex
    return db.insert_many([_to_row(e, rid) for e in body.items])


@app.put("/api/expenses/{expense_id}")
def update_expense(expense_id: str, body: ExpenseUpdate):
    data = body.model_dump(exclude_none=True)
    if "date" in data:
        data["date"] = data["date"].isoformat()
    if "name" in data:
        data["name"] = data["name"].strip()
    row = db.update_expense(expense_id, data)
    if not row:
        raise HTTPException(404, "ไม่พบรายการ")
    return row


@app.delete("/api/expenses/{expense_id}", status_code=204)
def delete_expense(expense_id: str):
    if not db.delete_expense(expense_id):
        raise HTTPException(404, "ไม่พบรายการ")


# ---------- step 6: dashboard / reports ----------
def _shift_month(y: int, m: int, delta: int) -> tuple[int, int]:
    idx = y * 12 + (m - 1) + delta
    return idx // 12, idx % 12 + 1


@app.get("/api/summary")
def summary(month: str = Query("", pattern=r"^(\d{4}-\d{2})?$"), trend_months: int = Query(6, ge=1, le=24)):
    """ยอดรวมทั้งหมดคำนวณจากรายการในฐานข้อมูล (รายวัน / รายเดือน / ตามหมวดหมู่)"""
    all_rows = db.list_expenses()
    rows = [r for r in all_rows if not month or r["date"].startswith(month)]
    total = round(sum(r["amount"] for r in rows), 2)

    by_cat = {c: {"category": c, "total": 0.0, "count": 0} for c in CATEGORY_NAMES}
    daily: dict[str, float] = defaultdict(float)
    for r in rows:
        by_cat[r["category"]]["total"] += r["amount"]
        by_cat[r["category"]]["count"] += 1
        daily[r["date"]] += r["amount"]
    cats = [{**v, "total": round(v["total"], 2), "share": (v["total"] / total) if total else 0} for v in by_cat.values()]
    top = max(cats, key=lambda c: c["total"]) if total else None

    today = Date.today()
    per_month: dict[str, float] = defaultdict(float)
    for r in all_rows:
        per_month[r["date"][:7]] += r["amount"]
    trend = []
    for i in range(trend_months - 1, -1, -1):
        y, m = _shift_month(today.year, today.month, -i)
        key = f"{y:04d}-{m:02d}"
        trend.append({"month": key, "total": round(per_month.get(key, 0.0), 2)})

    this_month = today.strftime("%Y-%m")
    return {
        "scope": month or "all",
        "total": total,
        "count": len(rows),
        "average": round(total / len(rows), 2) if rows else 0,
        "top_category": top["category"] if top else None,
        "by_category": cats,
        "daily": [{"date": d, "total": round(v, 2)} for d, v in sorted(daily.items(), reverse=True)],
        "monthly_trend": trend,
        "this_month_total": round(per_month.get(this_month, 0.0), 2),
    }


# ---------- frontend ----------
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
