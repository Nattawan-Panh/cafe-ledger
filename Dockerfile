# Café Ledger — container สำหรับ deploy (Railway / Hugging Face Spaces / เครื่องใดก็ได้ที่มี Docker)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    CAFE_DB_PATH=/data/cafe_ledger.db \
    CAFE_SEED_DEMO=1

# Tesseract OCR + ภาษาไทย/อังกฤษ (ติดตั้งบนเซิร์ฟเวอร์ ผู้ใช้ไม่ต้องติดตั้งเอง)
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-tha tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch รุ่น CPU (เล็กกว่ารุ่น CUDA หลาย GB) แล้วค่อยติดตั้งไลบรารีที่เหลือ
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY . .
RUN mkdir -p /data

EXPOSE 8000
# Railway กำหนดพอร์ตผ่านตัวแปร PORT; ถ้าไม่มีใช้ 8000
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
