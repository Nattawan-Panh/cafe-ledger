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

# ---------- การจัดประเภทบรรทัด ----------
# เทียบคำโดยตัดสระบน/ล่างและวรรณยุกต์ออกก่อน เพราะ OCR มักอ่านส่วนนี้ผิด/หาย
# (เช่น "ยอดรวม" -> "ยอครวม", "เงินสด" -> "เงนสด", "โต๊ะ" -> "โตะ")
_THAI_MARKS = re.compile("[ัิ-ฺ็-๎]")


def _key(s: str) -> str:
    s = _THAI_MARKS.sub("", s.lower())
    s = s.replace("ค", "ด").replace("0", "o")          # ด/ค และ o/0 ที่ OCR สับสนบ่อย
    return re.sub(r"^[^a-zก-๙]+", "", s)               # ตัดสัญลักษณ์นำหน้า เช่น "* ", "| "


def _words(*ws: str) -> list[str]:
    return [_key(w) for w in ws]


# ยอดรวม: ต้องอยู่ "ต้นบรรทัด" (กัน "ผลไม้รวม") — หลังเจอบรรทัดนี้จะไม่เก็บรายการสินค้าเพิ่ม
TOTAL_START = _words("รวมทั้งสิ้น", "รวมทั้งหมด", "รวมสุทธิ", "รวมเงิน", "ยอดสุทธิ", "ยอดรวม", "ยอดชำระ",
                     "ยอดเงิน", "ยอดที่ต้องชำระ", "ราคารวม", "ราคาสุทธิ", "สุทธิ", "total", "grand total",
                     "net total", "net amount", "amount due", "total due", "amount")
SUBTOTAL_START = _words("subtotal", "sub total", "sub-total", "ก่อนภาษี", "รวมก่อน", "ยอดก่อน")
# ข้อมูลประกอบใบเสร็จ (ไม่ใช่สินค้า) — ต้องอยู่ต้นบรรทัด
META_START = _words(
    "โต๊ะ", "table", "tbl", "คิว", "queue", "q no", "ออเดอร์", "bill", "บิล",
    "เลขที่", "receipt", "ใบเสร็จ", "ใบกำกับ", "invoice", "inv", "ref", "pos", "terminal", "tid", "mid",
    "ลูกค้า", "guest", "pax", "covers", "ท่าน", "cashier", "แคชเชียร์", "พนักงาน", "staff", "server", "ผู้ขาย",
    "เวลา", "time", "date", "วันที่", "tel", "phone", "โทร", "fax", "สาขา", "branch", "wifi", "password",
    "สมาชิก", "member", "คะแนน", "point", "แต้ม", "จำนวน", "qty", "items", "item(s)", "รายการ",
    "เงินสด", "cash", "เงินทอน", "ทอน", "change", "รับเงิน", "เงินรับ", "รับ", "ชำระ", "paid", "payment", "pay",
    "บัตร", "card", "credit", "debit", "visa", "master", "qr", "promptpay", "พร้อมเพย์", "โอน", "transfer",
    "ส่วนลด", "discount", "disc", "คูปอง", "coupon", "voucher", "service", "svc", "ค่าบริการ", "บริการ",
    "vat", "ภาษี", "tax", "rounding", "ปัดเศษ", "คงเหลือ", "balance", "tip", "ทิป",
)
# คำที่ชัดเจนว่าไม่ใช่สินค้า ไม่ว่าอยู่ตำแหน่งใด
META_ANYWHERE = _words("เลขประจำตัวผู้เสียภาษี", "tax id", "tax invoice", "vat 7", "vat7", "service charge",
                       "ขอบคุณ", "thank you", "promptpay", "พร้อมเพย์", "เงินทอน", "ส่วนลด", "discount")


def _starts(key: str, words: list[str]) -> bool:
    for w in words:
        if key.startswith(w):
            rest = key[len(w):len(w) + 1]
            # คำภาษาอังกฤษต้องจบคำ (กัน "table" ไปชน "tablet", "tel" ชน "teller")
            if not w[-1].isascii() or not rest or not rest.isalpha():
                return True
    return False


def line_kind(line: str) -> str:
    """total | subtotal | meta | other"""
    k = _key(line)
    if _starts(k, SUBTOTAL_START):
        return "subtotal"
    # "รวม" เดี่ยว ๆ ต้องตามด้วยตัวเลข/สัญลักษณ์ (กันชื่อเมนูอย่าง "รวมมิตร")
    if _starts(k, TOTAL_START) or re.match(r"รวม(?![ก-๙])", k):
        return "total"
    # "order" ต้องตามด้วยเลข/#/: (กันชื่อเมนูอย่าง "Order Special")
    if re.match(r"order\s*(?:no\.?|#|:|\d)", k):
        return "meta"
    if _starts(k, META_START) or any(w in k for w in META_ANYWHERE):
        return "meta"
    return "other"


# ราคาท้ายบรรทัด: 1,300.00 | 179,00 (OCR อ่านจุดเป็นจุลภาค) | 65.00 | 65
PRICE_AT_END = re.compile(r"(?<![\d.,:/#\-])(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+,\d{2}(?!\d)|\d+(?:\.\d{1,2})?)\s*(?:บาท|฿|thb|b)?\s*$", re.I)
# คอลัมน์ "จำนวน  ราคาต่อหน่วย" ที่อยู่ก่อนราคารวม เช่น "ต้มปลาคัง 1 200.00 200.00"
UNIT_COLUMNS = re.compile(r"\s+(?:(\d{1,3}|[lI|])\s+)?(\d[\d,]*[.,]\d{2})\s*$")
QTY_COLUMN = re.compile(r"\s+(\d{1,3})\s*$")
PRICE_ANY = re.compile(r"(?<![\d/:])(\d{1,3}(?:,\d{3})+(?:\.\d{2})|\d+\.\d{2}|\d+)(?![\d/:])")
LEADING_QTY = re.compile(r"^\s*(\d{1,3})\s*(?:x|×|\*|@|ชิ้น|ea|pcs)?\s+(?=\D)", re.I)
TRAILING_QTY = re.compile(r"\s+[x×%*]\s*(\d{1,3})\s*$", re.I)   # "ลาเต้ x2" (OCR อาจอ่าน x เป็น %)
TRAILING_UNIT = re.compile(r"\s+(\d{1,3})\s*(?:x|×|@|\*)\s*\d+(?:[.,]\d+)?\s*$", re.I)
LETTER = re.compile(r"[a-zA-Z฀-๿]")
DATE_NUM = re.compile(r"\b(\d{1,4})[/\-.](\d{1,2})[/\-.](\d{2,4})\b")
DATE_WORD = re.compile(r"(\d{1,2})\s*([ก-๙a-zA-Z.]+?)\.?\s*(\d{2,4})")


def _norm(s: str) -> str:
    s = s.translate(THAI_DIGITS).replace("\u200b", "")
    # Tesseract มักแยก "ำ" เป็น "ํ" + "า" (เช่น "ยอดชําระ") -> รวมกลับเป็นตัวเดียว
    s = re.sub("\u0e4d([\u0e48-\u0e4b]?)\u0e32", "\\1\u0e33", s)
    s = s.replace("น้า", "น้ำ")               # "น้า" ไม่ใช่คำที่พบในใบเสร็จ = "น้ำ" ที่ OCR อ่านตกหล่น
    return s.strip()


def _amount(s: str) -> float:
    if re.fullmatch(r"\d+,\d{2}", s):          # 179,00 = 179.00
        return float(s.replace(",", "."))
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


def _clean_name(name: str) -> str:
    name = TRAILING_UNIT.sub("", name)
    name = TRAILING_QTY.sub("", name)
    name = LEADING_QTY.sub("", name)
    name = re.sub(r"[.\-_:=|]{2,}", " ", name)
    name = re.sub(r"\s+", " ", name).strip(" .:-*#|")
    return name


def _price(line: str):
    """ราคาท้ายบรรทัด (ไม่นับตัวเลขที่เป็นจำนวนชิ้น เช่น "x2")"""
    m = PRICE_AT_END.search(line)
    if not m:
        return None
    before = line[: m.start()].rstrip()
    if before[-1:].lower() in ("x", "×", "@", "*"):
        return None
    return m


def parse_receipt(raw_text: str) -> dict:
    lines = [_norm(l) for l in (raw_text or "").splitlines()]
    lines = [l for l in lines if l]
    full = "\n".join(lines)

    merchant = ""
    for l in lines[:5]:
        if len(LETTER.findall(l)) >= 3 and not _price(l) and not parse_date(l) and line_kind(l) == "other":
            # ตัดเศษตัวอักษรจากโลโก้ที่นำหน้า (คำละ 1–2 ตัวอักษร) เช่น "B i BKRENTGROUP"
            merchant = re.sub(r"^(?:\S{1,2}\s+)+(?=\S{3,})", "", _clean_name(l))[:120]
            break

    totals, items, skipped = [], [], []
    ended = False                      # เจอยอดรวมแล้ว -> บรรทัดถัดไปเป็นการชำระเงิน/ท้ายใบเสร็จ
    for l in lines:
        kind = line_kind(l)
        m = _price(l)
        if kind in ("total", "subtotal"):
            if m and kind == "total":
                totals.append(_amount(m.group(1)))
            if m and items:
                ended = True
            if m:
                skipped.append(l)
            continue
        if not m:
            continue
        if kind == "meta" or ended or parse_date(l):
            skipped.append(l)
            continue
        head = l[: m.start()].rstrip()
        qty = None
        cols = UNIT_COLUMNS.search(head)
        if cols and len(LETTER.findall(head[: cols.start()])) >= 2:
            qty = int(cols.group(1)) if (cols.group(1) or "").isdigit() else (1 if cols.group(1) else None)
            head = head[: cols.start()]
        name = _clean_name(head)
        amount = _amount(m.group(1))
        if len(LETTER.findall(name)) < 2 or amount <= 0 or amount > 1_000_000:
            skipped.append(l)
            continue
        # บรรทัดที่ราคาเท่ากับผลรวมรายการก่อนหน้า = ยอดรวม (กรณี OCR อ่านคำว่า "รวม" ไม่ออก)
        running = round(sum(i["amount"] for i in items), 2)
        if len(items) >= 2 and abs(amount - running) < 0.01:
            totals.append(amount)
            ended = True
            skipped.append(l)
            continue
        qty_m = LEADING_QTY.match(head) or TRAILING_UNIT.search(head) or TRAILING_QTY.search(head)
        items.append({"name": name[:120], "amount": round(amount, 2),
                      "decimal": bool(re.search(r"[.,]\d{2}$", m.group(1))),
                      "quantity": qty or (int(qty_m.group(1)) if qty_m else 1), "line": l, "head": head})

    # ถ้าราคาส่วนใหญ่มีทศนิยม (เช่น 65.00) ตัวเลขที่ไม่มีทศนิยมมักเป็นเลขโต๊ะ/คิว/จำนวน
    dec = sum(i["decimal"] for i in items)
    if dec >= 2 and dec >= 0.6 * len(items):
        skipped += [i["line"] for i in items if not i["decimal"]]
        items = [i for i in items if i["decimal"]]
    tails = [QTY_COLUMN.search(i["head"]) for i in items]
    if len(items) >= 3 and sum(bool(t) for t in tails) >= 0.6 * len(items):
        for i, t in zip(items, tails):
            if t and len(LETTER.findall(i["head"][: t.start()])) >= 2:
                i["name"] = _clean_name(i["head"][: t.start()])
                i["quantity"] = int(t.group(1)) or 1
    items = [{k: v for k, v in i.items() if k not in ("decimal", "line", "head")} for i in items]

    items_sum = round(sum(i["amount"] for i in items), 2)
    total = max(totals) if totals else (items_sum or None)
    return {
        "merchant": merchant,
        "date": parse_date(full),
        "total": total,
        "items_sum": items_sum,
        "total_matches_items": bool(total) and abs((total or 0) - items_sum) < 0.01,
        "items": items,
        "skipped_lines": skipped,
    }
