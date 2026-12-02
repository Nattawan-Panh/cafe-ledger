"""OCR Component — อ่านข้อความจากภาพใบเสร็จด้วย Tesseract (ภาษาไทย + อังกฤษ)

OCR ไม่ใช่โมเดลจำแนกหมวดหมู่ ทำหน้าที่ดึงข้อความเพื่อส่งต่อให้ parser และ LSTM เท่านั้น
"""
from __future__ import annotations

import io
import shutil

from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

from .config import ALLOWED_IMAGE_FORMATS, OCR_LANG


class OCRError(Exception):
    pass


def available() -> dict:
    exe = shutil.which("tesseract")
    if not exe:
        return {"ready": False, "engine": "tesseract", "error": "ไม่พบโปรแกรม tesseract ในเครื่อง"}
    try:
        import pytesseract
        langs = pytesseract.get_languages(config="")
    except Exception as e:  # noqa: BLE001
        return {"ready": False, "engine": "tesseract", "error": str(e)}
    wanted = OCR_LANG.split("+")
    missing = [l for l in wanted if l not in langs]
    return {"ready": not missing, "engine": "tesseract", "languages": [l for l in wanted if l in langs],
            "error": f"ไม่พบภาษา: {', '.join(missing)}" if missing else None}


def load_image(data: bytes) -> Image.Image:
    """ตรวจว่าเป็นไฟล์ภาพจริง (ไม่เชื่อนามสกุลหรือ content-type จากผู้ใช้)"""
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise OCRError("ไฟล์ไม่ใช่รูปภาพที่ระบบรองรับ") from e
    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise OCRError("รองรับเฉพาะ JPG, PNG และ WEBP")
    img = Image.open(io.BytesIO(data))
    if img.width * img.height > 40_000_000:
        raise OCRError("ภาพมีขนาดใหญ่เกินไป")
    return ImageOps.exif_transpose(img)


def preprocess(img: Image.Image) -> Image.Image:
    g = img.convert("L")
    if g.width < 1400:  # ขยายภาพเล็กให้ตัวอักษรไทย (สระ/วรรณยุกต์) ชัดขึ้น
        scale = 1400 / g.width
        g = g.resize((int(g.width * scale), int(g.height * scale)), Image.LANCZOS)
    g = ImageOps.autocontrast(g, cutoff=1)
    return g.filter(ImageFilter.SHARPEN)


def read_text(data: bytes) -> str:
    status = available()
    if not status["ready"]:
        raise OCRError(status["error"] or "OCR ไม่พร้อมใช้งาน")
    import pytesseract
    img = preprocess(load_image(data))
    lang = "+".join(status["languages"])
    # psm 4 = คอลัมน์เดียวที่มีขนาดตัวอักษรต่างกัน เหมาะกับใบเสร็จ; preserve spaces ช่วยแยกชื่อ/ราคา
    return pytesseract.image_to_string(img, lang=lang, config="--oem 1 --psm 4 -c preserve_interword_spaces=1")
