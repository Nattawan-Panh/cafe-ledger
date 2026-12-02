import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT / "frontend"
ARTIFACT_DIR = Path(os.getenv("CAFE_MODEL_DIR", ROOT / "ml" / "artifacts"))
MODEL_PATH = ARTIFACT_DIR / "expense_lstm.pt"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
DB_PATH = Path(os.getenv("CAFE_DB_PATH", ROOT / "data" / "cafe_ledger.db"))

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
OCR_LANG = os.getenv("CAFE_OCR_LANG", "tha+eng")
