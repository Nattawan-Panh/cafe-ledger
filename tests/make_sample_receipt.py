"""สร้างภาพใบเสร็จตัวอย่าง (ภาษาไทย) สำหรับทดสอบ OCR — python tests/make_sample_receipt.py"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "sample_receipt.png"
FONT_CANDIDATES = ["/usr/share/fonts/truetype/tlwg/Loma.ttf", "/usr/share/fonts/opentype/tlwg/Loma.otf",
                   "C:/Windows/Fonts/tahoma.ttf", "/Library/Fonts/Thonburi.ttf"]

LINES = [
    ("ร้านวัตถุดิบเบเกอรี่ สุขใจ", None),
    ("วันที่ 21/11/2569  เวลา 14:32", None),
    ("-" * 34, None),
    ("แป้งเค้ก ตราบัวแดง 1 กก.", "90.00"),
    ("เนยจืด 454g", "189.00"),
    ("นมสด 2 ลิตร", "96.00"),
    ("เมล็ดกาแฟคั่วกลาง 500g", "450.00"),
    ("แก้วกระดาษ 12oz แพ็ค 50", "125.00"),
    ("น้ำยาล้างจาน", "35.00"),
    ("-" * 34, None),
    ("รวมทั้งสิ้น", "985.00"),
    ("เงินสด", "1,000.00"),
    ("ทอน", "15.00"),
]


def main():
    font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    font = ImageFont.truetype(font_path, 34) if font_path else ImageFont.load_default()
    w, lh = 760, 58
    img = Image.new("RGB", (w, 60 + lh * len(LINES)), "white")
    d = ImageDraw.Draw(img)
    y = 30
    for left, right in LINES:
        d.text((40, y), left, fill="black", font=font)
        if right:
            tw = d.textlength(right, font=font)
            d.text((w - 40 - tw, y), right, fill="black", font=font)
        y += lh
    img.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
