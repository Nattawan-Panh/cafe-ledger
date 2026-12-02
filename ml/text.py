"""Text preprocessing, tokenization และ vocabulary สำหรับชื่อรายการสินค้า

ภาษาไทยไม่มีการเว้นวรรคระหว่างคำ จึงใช้ tokenization ระดับตัวอักษร (character-level)
เป็นค่าเริ่มต้น ซึ่งทนต่อคำสะกดผิดจาก OCR ได้ดี และไม่ต้องพึ่งตัวตัดคำภายนอก
ตัวเลขทั้งหมดถูกแทนด้วย "0" เพื่อไม่ให้โมเดลจำขนาด/ราคาแทนความหมายของสินค้า
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

PAD, UNK = "<pad>", "<unk>"
MAX_LEN = 48

_UNIT_NOISE = re.compile(r"[\"'`~!@#$%^&*()_+=\[\]{}|\\;:<>?,/]+")
_SPACES = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+([.,]\d+)?")


def clean_text(text: str) -> str:
    """1. Text Preprocessing: normalize unicode, lowercase, ตัดสัญลักษณ์ และแทนตัวเลข"""
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.lower()
    text = _DIGITS.sub("0", text)
    text = _UNIT_NOISE.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """2. Tokenization: แบ่งเป็นตัวอักษร (ช่องว่างถือเป็น token หนึ่งตัว)"""
    return list(clean_text(text))


class Vocab:
    """3. Vocabulary and Numerical Encoding"""

    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}

    @classmethod
    def build(cls, texts, min_freq: int = 1) -> "Vocab":
        counter = Counter()
        for t in texts:
            counter.update(tokenize(t))
        itos = [PAD, UNK] + sorted(tok for tok, c in counter.items() if c >= min_freq)
        return cls(itos)

    def encode(self, text: str, max_len: int = MAX_LEN) -> list[int]:
        ids = [self.stoi.get(t, 1) for t in tokenize(text)][:max_len]
        return ids or [1]

    def __len__(self) -> int:
        return len(self.itos)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
