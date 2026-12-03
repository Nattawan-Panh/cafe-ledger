"""สร้างภาพใบเสร็จตัวอย่าง (ภาษาไทย) สำหรับทดสอบ OCR — python tests/make_sample_receipt.py"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT_CANDIDATES = ["/usr/share/fonts/truetype/tlwg/Loma.ttf", "/usr/share/fonts/opentype/tlwg/Loma.otf",
                   "C:/Windows/Fonts/tahoma.ttf", "/Library/Fonts/Thonburi.ttf"]

CAFE_LINES = [
    ("Sweet Moment Café", None),
    ("โต๊ะ 5          คิว 23", None),
    ("วันที่ 02/12/2569  เวลา 14:30", None),
    ("-" * 34, None),
    ("ลาเต้เย็น x2", "130.00"),
    ("ชาไทย", "60.00"),
    ("เค้กช็อกโกแลต", "95.00"),
    ("ครัวซองต์อัลมอนด์", "85.00"),
    ("-" * 34, None),
    ("รวม 4 รายการ", "370.00"),
    ("Service Charge 10%", "37.00"),
    ("VAT 7%", "28.49"),
    ("ยอดรวม", "435.49"),
    ("เงินสด", "500.00"),
    ("เงินทอน", "64.51"),
]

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


def render(lines, out: Path):
    font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    font = ImageFont.truetype(font_path, 34) if font_path else ImageFont.load_default()
    w, lh = 760, 58
    img = Image.new("RGB", (w, 60 + lh * len(lines)), "white")
    d = ImageDraw.Draw(img)
    y = 30
    for left, right in lines:
        d.text((40, y), left, fill="black", font=font)
        if right:
            tw = d.textlength(right, font=font)
            d.text((w - 40 - tw, y), right, fill="black", font=font)
        y += lh
    img.save(out)
    print("saved", out)


def main():
    render(LINES, HERE / "sample_receipt.png")              # ใบเสร็จซื้อวัตถุดิบ
    render(CAFE_LINES, HERE / "sample_cafe_receipt.png")    # ใบเสร็จร้านอาหาร/คาเฟ่ (มีโต๊ะ คิว เวลา ฯลฯ)


if __name__ == "__main__":
    main()
