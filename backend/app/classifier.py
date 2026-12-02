"""โหลดโมเดล LSTM ที่ฝึกแล้ว และให้บริการทำนายหมวดหมู่ (Classify Expense Category)"""
from __future__ import annotations

import threading

import torch

from ml.model import ExpenseLSTM, collate
from ml.text import Vocab

from .config import MODEL_PATH


class ExpenseClassifier:
    def __init__(self):
        self._lock = threading.Lock()
        self.model: ExpenseLSTM | None = None
        self.vocab: Vocab | None = None
        self.categories: list[str] = []
        self.optimizer: str | None = None
        self.error: str | None = None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        with self._lock:
            if not MODEL_PATH.exists():
                self.model, self.error = None, f"ไม่พบไฟล์โมเดล {MODEL_PATH.name} — รัน python -m ml.train ก่อน"
                return
            ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
            model = ExpenseLSTM(**ckpt["config"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.model, self.vocab = model, Vocab(ckpt["vocab"])
            self.categories, self.optimizer, self.error = ckpt["categories"], ckpt.get("optimizer"), None

    @torch.no_grad()
    def predict(self, names: list[str], top_k: int = 3) -> list[dict]:
        if not self.ready:
            raise RuntimeError(self.error or "model not loaded")
        batch = [(self.vocab.encode(n), 0) for n in names]
        x, lengths, _ = collate(batch)
        probs = torch.softmax(self.model(x, lengths), dim=1)
        out = []
        for name, p in zip(names, probs):
            vals, idx = p.topk(min(top_k, len(self.categories)))
            top = [{"category": self.categories[i], "confidence": round(float(v), 4)} for v, i in zip(vals, idx)]
            out.append({"name": name, "category": top[0]["category"], "confidence": top[0]["confidence"], "top": top})
        return out


classifier = ExpenseClassifier()
