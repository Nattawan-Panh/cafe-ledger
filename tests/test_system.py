"""ทดสอบระบบตาม Proposal 3.3 — รัน: python -m pytest -q"""
import os
import tempfile
from pathlib import Path

import pytest

os.environ["CAFE_DB_PATH"] = str(Path(tempfile.mkdtemp()) / "test.db")

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.main import app  # noqa: E402
from backend.app.receipt_parser import parse_date, parse_receipt  # noqa: E402

SAMPLE = Path(__file__).parent / "sample_receipt.png"
CAFE_SAMPLE = Path(__file__).parent / "sample_cafe_receipt.png"
TEXT = """ร้านทดสอบ
วันที่ 21/11/2569
2 x แป้งเค้ก 1 กก.     90.00
ผลไม้รวมกระป๋อง       45.50
แก้วกระดาษ แพ็ค 50  1,250.00
Subtotal              1,385.50
รวมทั้งสิ้น            1,385.50
เงินสด                2,000.00
ทอน                     614.50
"""


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_parse_receipt_items_total_and_date():
    r = parse_receipt(TEXT)
    assert r["merchant"] == "ร้านทดสอบ"
    assert r["date"] == "2026-11-21"
    assert [i["amount"] for i in r["items"]] == [90.0, 45.5, 1250.0]
    assert r["items"][1]["name"] == "ผลไม้รวมกระป๋อง"     # "รวม" กลางชื่อไม่ถูกตีเป็นยอดรวม
    assert r["items"][0]["quantity"] == 2
    assert r["total"] == 1385.5 and r["total_matches_items"]


@pytest.mark.parametrize("s,expected", [
    ("22 พ.ย. 2569", "2026-11-22"), ("2026-11-03", "2026-11-03"), ("05/11/69", "2026-11-05"),
    ("12 Nov 2026", "2026-11-12"), ("๒๑/๑๑/๒๕๖๙", "2026-11-21"), ("ไม่มีวันที่", None),
])
def test_parse_date(s, expected):
    assert parse_date(s) == expected


def test_ocr_reads_sample(client):
    if not client.get("/api/health").json()["ocr"]["ready"]:
        pytest.skip("tesseract not installed")
    if not SAMPLE.exists():
        pytest.skip("run tests/make_sample_receipt.py first")
    r = client.post("/api/ocr", files={"file": ("r.png", SAMPLE.read_bytes(), "image/png")}).json()
    assert r["total"] == 985.0
    assert len(r["items"]) >= 5


def test_ocr_rejects_non_image(client):
    r = client.post("/api/ocr", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422


def test_predict_returns_known_category(client):
    if not client.get("/api/health").json()["model"]["ready"]:
        pytest.skip("model not trained")
    res = client.post("/api/predict", json={"names": ["เมล็ดกาแฟคั่วกลาง", "แก้วกระดาษ 16oz"]}).json()["results"]
    assert res[0]["category"] == "วัตถุดิบเครื่องดื่ม"
    assert res[1]["category"] == "บรรจุภัณฑ์"
    assert 0 <= res[0]["confidence"] <= 1


def test_saved_record_matches_and_dashboard_totals(client):
    items = [
        {"name": "นมสด", "amount": 96, "date": "2026-10-05", "category": "วัตถุดิบเครื่องดื่ม",
         "predicted_category": "วัตถุดิบเครื่องดื่ม", "confidence": 0.9, "source": "ocr"},
        {"name": "เนยจืด", "amount": 189.5, "date": "2026-10-05", "category": "วัตถุดิบทำขนม",
         "predicted_category": "วัตถุดิบเครื่องดื่ม", "confidence": 0.4, "source": "ocr"},
        {"name": "ถุงขยะ", "amount": 50, "date": "2026-09-30", "category": "อุปกรณ์ทำความสะอาด"},
    ]
    saved = client.post("/api/expenses/bulk", json={"items": items}).json()
    assert [(s["name"], s["amount"], s["date"], s["category"]) for s in saved] == \
           [(i["name"], i["amount"], i["date"], i["category"]) for i in items]
    s = client.get("/api/summary?month=2026-10").json()
    assert s["total"] == 285.5 and s["count"] == 2
    assert {d["date"]: d["total"] for d in s["daily"]} == {"2026-10-05": 285.5}
    cats = {c["category"]: c["total"] for c in s["by_category"]}
    assert cats["วัตถุดิบทำขนม"] == 189.5 and cats["อุปกรณ์ทำความสะอาด"] == 0
    from backend.app.db import prediction_agreement
    usage = prediction_agreement()
    assert usage["predicted_items"] == 2 and usage["accepted_without_change"] == 1


def test_edit_and_delete(client):
    e = client.post("/api/expenses", json={"name": "ค่าแก๊ส", "amount": 420, "date": "2026-11-01",
                                           "category": "อื่น ๆ"}).json()
    assert client.put(f"/api/expenses/{e['id']}", json={"amount": 450}).json()["amount"] == 450
    assert client.delete(f"/api/expenses/{e['id']}").status_code == 204
    assert client.delete(f"/api/expenses/{e['id']}").status_code == 404


@pytest.mark.parametrize("bad", [
    {"amount": -1}, {"category": "hack"}, {"date": "2026-13-40"}, {"name": ""},
])
def test_validation(client, bad):
    body = {"name": "x", "amount": 10, "date": "2026-11-01", "category": "อื่น ๆ", **bad}
    assert client.post("/api/expenses", json=body).status_code == 422


def test_password_protection(monkeypatch):
    import base64
    import backend.app.main as m
    monkeypatch.setattr(m, "APP_PASSWORD", "s3cret")
    with TestClient(m.app) as c:
        assert c.get("/api/health").status_code == 200            # health check ไม่ต้องใช้รหัส
        assert c.get("/api/expenses").status_code == 401
        assert c.get("/").status_code == 401
        bad = base64.b64encode(b"cafe:wrong").decode()
        assert c.get("/api/expenses", headers={"Authorization": f"Basic {bad}"}).status_code == 401
        ok = base64.b64encode(b"cafe:s3cret").decode()
        assert c.get("/api/expenses", headers={"Authorization": f"Basic {ok}"}).status_code == 200


# ---------- ใบเสร็จร้านอาหาร/คาเฟ่: ต้องไม่เก็บเลขโต๊ะ คิว เวลา ยอดรวม การชำระเงิน ----------
CAFE_TEXT = """Sweet Moment Café
สาขาสยาม
โต๊ะ 5
คิว 23
Order #1045
วันที่ 02/12/2569 เวลา 14:30
พนักงาน: มายด์
ลูกค้า 2 ท่าน
ลาเต้เย็น x2 130.00
ชาไทย 60.00
เค้กช็อกโกแลต 95.00
รวมมิตรน้ำแข็งใส 85.00
รวม 4 รายการ
Subtotal 370.00
Service Charge 10% 37.00
VAT 7% 28.49
ยอดรวม 435.49
เงินสด 500.00
เงินทอน 64.51
Tel. 02-123-4567
ขอบคุณที่ใช้บริการ
"""
# OCR อ่านคำสำคัญเพี้ยน: "ยอดรวม"->"ยอครวม", "เงินสด"->"เงนสด", "โต๊ะ"->"โตะ"
NOISY_TEXT = """Sweet Moment Cafe
โตะ 5
Table 5
คิว: 23
Time 14:30
ลาเต้เย็น 130.00
ชาไทย 60.00
Pastel Cake 95.00
ยอครวม 285.00
เงนสด 500.00
ทอน 215.00
"""
INTEGER_TEXT = """ร้านกาแฟบ้านสวน
โต๊ะ 12
อเมริกาโน่ 55
มัทฉะลาเต้ 75
บราวนี่ 45
รวม 175
รับเงิน 200
ทอน 25
"""


@pytest.mark.parametrize("text,names,total", [
    (CAFE_TEXT, ["ลาเต้เย็น", "ชาไทย", "เค้กช็อกโกแลต", "รวมมิตรน้ำแข็งใส"], 435.49),
    (NOISY_TEXT, ["ลาเต้เย็น", "ชาไทย", "Pastel Cake"], 285.0),
    (INTEGER_TEXT, ["อเมริกาโน่", "มัทฉะลาเต้", "บราวนี่"], 175.0),
])
def test_parse_only_food_items(text, names, total):
    r = parse_receipt(text)
    assert [i["name"] for i in r["items"]] == names
    assert r["total"] == total


def test_trailing_quantity():
    r = parse_receipt(CAFE_TEXT)
    assert r["items"][0]["quantity"] == 2 and r["items"][0]["amount"] == 130.0


def test_ocr_cafe_receipt_image(client):
    if not client.get("/api/health").json()["ocr"]["ready"]:
        pytest.skip("tesseract not installed")
    if not CAFE_SAMPLE.exists():
        pytest.skip("run tests/make_sample_receipt.py first")
    r = client.post("/api/ocr", files={"file": ("c.png", CAFE_SAMPLE.read_bytes(), "image/png")}).json()
    assert [i["amount"] for i in r["items"]] == [130.0, 60.0, 95.0, 85.0]
    assert r["total"] == 435.49


def test_real_restaurant_receipt_ocr_text():
    """ข้อความ OCR จริงจากรูปใบเสร็จร้านอาหาร: มีคอลัมน์ จำนวน/ราคาต่อหน่วย/ราคารวม,
    ราคาที่ OCR อ่านจุดเป็นจุลภาค (179,00), "ยอดชําระ" ที่ OCR แยกสระ และ "น้า" แทน "น้ำ" """
    text = (Path(__file__).parent / "fixture_ocr_restaurant.txt").read_text(encoding="utf-8")
    r = parse_receipt(text)
    assert len(r["items"]) == 15
    assert r["total"] == 1300.0 and r["total_matches_items"]
    names = [i["name"] for i in r["items"]]
    assert "ต้มปลาคัง" in names and "น้ำแข็ง" in names and "LEO 3 ขวด" in names
    assert not any("ยอด" in n for n in names)
    assert next(i for i in r["items"] if i["name"] == "น้ำ")["quantity"] == 2
    assert r["merchant"] == "BKRENTGROUP"
