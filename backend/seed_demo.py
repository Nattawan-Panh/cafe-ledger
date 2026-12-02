"""เพิ่มข้อมูลจำลองสำหรับสาธิต Dashboard — python -m backend.seed_demo [--reset]
ข้อมูลนี้เป็นข้อมูลจำลอง ไม่ใช่ข้อมูลจริงของร้าน ลบได้จากหน้าประวัติ หรือรันด้วย --reset
"""
import argparse
import random
from datetime import date

from backend.app import db

DEMO = [
    ("แป้งเค้ก ตราบัวแดง 1 กก.", 45, "วัตถุดิบทำขนม", "ร้านวัตถุดิบเบเกอรี่"),
    ("เนยจืด 454g", 189, "วัตถุดิบทำขนม", "ร้านวัตถุดิบเบเกอรี่"),
    ("วิปปิ้งครีม 1 ลิตร", 265, "วัตถุดิบทำขนม", "แม็คโคร"),
    ("ไข่ไก่ 30 ฟอง", 135, "วัตถุดิบทำขนม", "ตลาด"),
    ("น้ำตาลทราย 1 กก.", 28, "วัตถุดิบทำขนม", "แม็คโคร"),
    ("เมล็ดกาแฟคั่วกลาง 1 กก.", 850, "วัตถุดิบเครื่องดื่ม", "โรงคั่วกาแฟ"),
    ("นมสด 2 ลิตร", 96, "วัตถุดิบเครื่องดื่ม", "แม็คโคร"),
    ("ไซรัปคาราเมล Monin", 320, "วัตถุดิบเครื่องดื่ม", "ร้านอุปกรณ์กาแฟ"),
    ("ผงมัทฉะ 100g", 450, "วัตถุดิบเครื่องดื่ม", "ร้านชา"),
    ("แก้วกระดาษ 12oz แพ็ค 50", 125, "บรรจุภัณฑ์", "ร้านบรรจุภัณฑ์"),
    ("กล่องเค้กชิ้น 100 ใบ", 380, "บรรจุภัณฑ์", "ร้านบรรจุภัณฑ์"),
    ("หลอดกระดาษ 100 ชิ้น", 95, "บรรจุภัณฑ์", "ร้านบรรจุภัณฑ์"),
    ("น้ำยาล้างจาน 3.8 ลิตร", 175, "อุปกรณ์ทำความสะอาด", "แม็คโคร"),
    ("ถุงมือไนไตรล์ size m", 220, "อุปกรณ์ทำความสะอาด", "ร้านอุปกรณ์"),
    ("ค่าแก๊สหุงต้ม 15 กก.", 420, "อื่น ๆ", "ร้านแก๊ส"),
    ("กระดาษความร้อน 10 ม้วน", 150, "อื่น ๆ", "ร้านเครื่องเขียน"),
]


def seed(reset: bool = False) -> int:
    db.init_db()
    if reset:
        with db.connect() as c:
            c.execute("DELETE FROM expenses")
    rnd = random.Random(7)
    t = date.today()
    items = []
    for back in range(6):
        y, m = divmod(t.year * 12 + t.month - 1 - back, 12)
        for name, amt, cat, shop in rnd.sample(DEMO, 8):
            day = rnd.randint(1, t.day if back == 0 else 28)
            items.append({"name": name, "amount": round(amt * rnd.uniform(0.9, 1.15), 2),
                          "date": date(y, m + 1, day).isoformat(), "category": cat,
                          "merchant": f"{shop} (ข้อมูลจำลอง)", "source": "manual"})
    db.insert_many(items)
    return len(items)


def seed_if_empty() -> int:
    """ใช้ตอนเริ่มเซิร์ฟเวอร์ (CAFE_SEED_DEMO=1): ใส่ข้อมูลจำลองเฉพาะเมื่อฐานข้อมูลยังว่าง"""
    db.init_db()
    with db.connect() as c:
        if c.execute("SELECT COUNT(*) FROM expenses").fetchone()[0]:
            return 0
    return seed()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="ลบข้อมูลทั้งหมดก่อนเพิ่มข้อมูลจำลอง")
    args = ap.parse_args()
    print(f"เพิ่มข้อมูลจำลอง {seed(args.reset)} รายการ")


if __name__ == "__main__":
    main()
