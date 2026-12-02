"""แยกข้อมูลที่เกี่ยวข้องจากข้อความ OCR: ชื่อร้าน, วันที่, ยอดรวม, รายการสินค้า + ราคา

ใบเสร็จมีรูปแบบหลากหลาย จึงใช้กฎ (heuristics) แบบอ่านง่ายและแก้ไขได้ ผลลัพธ์ทุกครั้ง
ต้องผ่านการตรวจสอบโดยผู้ใช้ก่อนบันทึก (Proposal 2.2 ขั้นตอนที่ 5)
"""
from __future__ import annotations

import re
from datetime import date

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

THAI_MONTHS = {
    "ม.ค": 1, "มกราคม": 1, "ก.พ": 2, "กุมภาพันธ์": 2, "มี.ค": 3, "มีนาคม": 3, "เม.ย": 4, "เมษายน": 4,
    "พ.ค": 5, "พฤษภาคม": 5, "มิ.ย": 6, "มิถุนายน": 6, "ก.ค": 7, "กรกฎาคม": 7, "ส.ค": 8, "สิงหาคม": 8,
    "ก.ย": 9, "กันยายน": 9, "ต.ค": 10, "ตุลาคม": 10, "พ.ย": 11, "พฤศจิกายน": 11, "ธ.ค": 12, "ธันวาคม": 12,
}
EN_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}

# บรรทัดยอดรวมต้อง "ขึ้นต้น" ด้วยคำเหล่านี้ (กันไม่ให้ชนกับชื่อสินค้า เช่น "ผลไม้รวม")
TOTAL_RE = re.compile(r"^[^\wก-๙]*(รวมทั้งสิ้น|ยอดสุทธิ|ยอดรวม|รวมเงิน|รวม|grand\s*total|net\s*total|total|amount\s*due|ยอดชำระ)", re.I)
SUBTOTAL_RE = re.compile(r"sub\s*total|ก่อนภาษี|vat|ภาษี", re.I)
SKIP_WORDS = [
    "grand total", "net total", "total", "amount due", "รวมทั้งสิ้น", "ยอดสุทธิ", "ยอดรวม", "รวมเงิน", "ยอดชำระ",
    "subtotal", "sub total", "vat", "ภาษี", "tax", "เงินสด", "cash", "ทอน", "change", "ส่วนลด", "discount",
    "ชำระ", "บัตร", "card", "credit", "qr", "promptpay", "พร้อมเพย์", "โอน", "transfer", "tel", "โทร",
    "เลขประจำตัว", "ใบกำกับ", "invoice", "receipt", "ใบเสร็จ", "สมาชิก", "member", "คะแนน", "point",
    "rounding", "ปัดเศษ", "จำนวนชิ้น", "items", "qty", "pos", "cashier", "พนักงาน", "เลขที่", "no.", "ขอบคุณ",
    "thank", "service charge", "ค่าบริการ", "balance", "คงเหลือ",
]

PRICE_AT_END = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s*(?:บาท|฿|thb|b)?\s*$", re.I)
PRICE_ANY = re.compile(r"(?<![\d/:])(\d{1,3}(?:,\d{3})+(?:\.\d{2})|\d+\.\d{2}|\d+)(?![\d/:])")
LEADING_QTY = re.compile(r"^\s*(\d{1,3})\s*(?:x|×|\*|@|ชิ้น|ea|pcs)?\s+(?=\D)", re.I)
TRAILING_UNIT = re.compile(r"\s+(\d{1,3})\s*(?:x|×|@|\*)\s*\d+(?:[.,]\d+)?\s*$", re.I)
LETTER = re.compile(r"[a-zA-Z฀-๿]")
DATE_NUM = re.compile(r"\b(\d{1,4})[/\-.](\d{1,2})[/\-.](\d{2,4})\b")
DATE_WORD = re.compile(r"(\d{1,2})\s*([ก-๙a-zA-Z.]+?)\.?\s*(\d{2,4})")


def _norm(s: str) -> str:
    return s.translate(THAI_DIGITS).replace("​", "").strip()


def _amount(s: str) -> float:
    return float(s.replace(",", ""))


def _year(y: int) -> int:
    today = date.today()
    if y >= 2400:              # พ.ศ. 4 หลัก
        return y - 543
    if y < 100:                # ปี 2 หลัก: ถ้าเกินปีปัจจุบัน (ค.ศ.) ถือว่าเป็น พ.ศ.
        return 2000 + y if y <= today.year % 100 + 1 else 2500 + y - 543
    return y


def _valid(y: int, m: int, d: int) -> str | None:
    try:
        dt = date(y, m, d)
    except ValueError:
        return None
    return dt.isoformat() if 2000 <= dt.year <= date.today().year + 1 else None


def parse_date(text: str) -> str | None:
    text = text.translate(THAI_DIGITS)
    for m in DATE_NUM.finditer(text):
        a, b, c = m.groups()
        if len(a) == 4:                                  # YYYY-MM-DD
            r = _valid(_year(int(a)), int(b), int(c))
        else:                                            # DD/MM/YYYY (รูปแบบไทย)
            r = _valid(_year(int(c)), int(b), int(a))
        if r:
            return r
    for m in DATE_WORD.finditer(text):
        d, mon, y = m.groups()
        key = mon.strip(".").lower()
        month = next((v for k, v in THAI_MONTHS.items() if key.startswith(k.replace(".", "")) or key == k), None)
        month = month or EN_MONTHS.get(key[:3])
        if month:
            r = _valid(_year(int(y)), month, int(d))
            if r:
                return r
    return None


def _is_skip(line: str) -> bool:
    low = line.lower()
    return any(w in low for w in SKIP_WORDS)


def _clean_name(name: str) -> str:
    name = TRAILING_UNIT.sub("", name)
    name = LEADING_QTY.sub("", name)
    name = re.sub(r"[.\-_:=|]{2,}", " ", name)
    name = re.sub(r"\s+", " ", name).strip(" .:-*#|")
    return name


def parse_receipt(raw_text: str) -> dict:
    lines = [_norm(l) for l in (raw_text or "").splitlines()]
    lines = [l for l in lines if l]
    full = "\n".join(lines)

    merchant = ""
    for l in lines[:5]:
        if len(LETTER.findall(l)) >= 3 and not PRICE_AT_END.search(l) and not parse_date(l) and not _is_skip(l):
            merchant = _clean_name(l)[:120]
            break

    totals, items = [], []
    for l in lines:
        if TOTAL_RE.search(l):
            nums = PRICE_ANY.findall(l)
            if nums and not SUBTOTAL_RE.search(l):
                totals.append(_amount(nums[-1]))
            continue
        if _is_skip(l):
            continue
        m = PRICE_AT_END.search(l)
        if not m:
            continue
        name = _clean_name(l[: m.start()])
        if len(LETTER.findall(name)) < 2 or parse_date(l):
            continue
        amount = _amount(m.group(1))
        if amount <= 0 or amount > 1_000_000:
            continue
        qty_m = LEADING_QTY.match(l[: m.start()]) or TRAILING_UNIT.search(l[: m.start()])
        items.append({"name": name[:120], "amount": round(amount, 2),
                      "quantity": int(qty_m.group(1)) if qty_m else 1})

    items_sum = round(sum(i["amount"] for i in items), 2)
    total = max(totals) if totals else (items_sum or None)
    return {
        "merchant": merchant,
        "date": parse_date(full),
        "total": total,
        "items_sum": items_sum,
        "total_matches_items": bool(total) and abs((total or 0) - items_sum) < 0.01,
        "items": items,
    }
