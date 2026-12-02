"""ส่วนกลางสำหรับการฝึก/ประเมินโมเดล — ใช้ร่วมกันโดย ml.train และ ml.experiments

การตั้งค่าทุกอย่างอยู่ใน dict `cfg` เพื่อให้แต่ละการทดลองเปลี่ยนเฉพาะค่าที่ต้องการเทียบ
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import nn
from torch.utils.data import DataLoader

from ml.categories import CATEGORY_NAMES, NAME_TO_INDEX
from ml.model import ExpenseLSTM, collate
from ml.text import Vocab

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "ml" / "artifacts"
DATA = ROOT / "data" / "expense_items.csv"

# LSTM ก่อน Tuning: ค่ามาตรฐานทั่วไป ยังไม่ได้ปรับแต่งใด ๆ
BASELINE_CONFIG = {
    "embed": 64, "hidden": 128,
    "optimizer": "adam", "lr": 1e-3, "momentum": 0.0,
    "batch": 32, "epochs": 20,
    "scheduler": "none",           # none | plateau | cosine
    "dropout": 0.0, "weight_decay": 0.0, "class_weights": False,
    "early_stopping": False, "patience": 4,
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(path=DATA) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["name", "category"])
    df = df[df["category"].isin(CATEGORY_NAMES)].reset_index(drop=True)
    if "group" not in df:
        df["group"] = df["name"]
    return df


def split(df: pd.DataFrame, seed: int = 42, method: str = "group"):
    """70:15:15
    group      : สินค้าพื้นฐานเดียวกันจะไม่อยู่ข้ามชุด -> วัดการจำแนกสินค้าที่ไม่เคยเห็น (เข้มงวด)
    stratified : สุ่มแบบรักษาสัดส่วนหมวด -> วัดสินค้าที่เคยเห็นแต่ชื่อ/ยี่ห้อ/ขนาดต่างกัน
    """
    if method == "stratified":
        tr, rest = train_test_split(df, test_size=0.30, stratify=df["category"], random_state=seed)
        va, te = train_test_split(rest, test_size=0.50, stratify=rest["category"], random_state=seed)
        return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr, rest = next(g1.split(df, groups=df["group"]))
    rest_df = df.iloc[rest]
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va, te = next(g2.split(rest_df, groups=rest_df["group"]))
    return (df.iloc[tr].reset_index(drop=True), rest_df.iloc[va].reset_index(drop=True),
            rest_df.iloc[te].reset_index(drop=True))


class Prepared:
    """ข้อมูลที่ encode แล้ว — แบ่งข้อมูลครั้งเดียว ใช้ซ้ำทุกการทดลอง (เทียบกันอย่างยุติธรรม)"""

    def __init__(self, df: pd.DataFrame, split_seed: int = 42, method: str = "group"):
        self.train_df, self.val_df, self.test_df = split(df, split_seed, method)
        self.method = method
        self.vocab = Vocab.build(self.train_df["name"])
        enc = lambda d: [(self.vocab.encode(n), NAME_TO_INDEX[c]) for n, c in zip(d["name"], d["category"])]
        self.train_ds, self.val_ds, self.test_ds = enc(self.train_df), enc(self.val_df), enc(self.test_df)
        self.val_dl = DataLoader(self.val_ds, batch_size=256, collate_fn=collate)
        self.test_dl = DataLoader(self.test_ds, batch_size=256, collate_fn=collate)
        counts = np.bincount([y for _, y in self.train_ds], minlength=len(CATEGORY_NAMES))
        self.class_w = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    crit = nn.CrossEntropyLoss()
    for x, lengths, y in loader:
        logits = model(x, lengths)
        loss_sum += crit(logits, y).item() * len(y)
        n += len(y)
        ys += y.tolist()
        ps += logits.argmax(1).tolist()
    return np.array(ys), np.array(ps), loss_sum / max(n, 1)


def metrics(y, p) -> dict:
    labels = list(range(len(CATEGORY_NAMES)))
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_precision": float(precision_score(y, p, average="macro", labels=labels, zero_division=0)),
        "macro_recall": float(recall_score(y, p, average="macro", labels=labels, zero_division=0)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
    }


def build_model(cfg: dict, vocab_size: int) -> ExpenseLSTM:
    return ExpenseLSTM(vocab_size, len(CATEGORY_NAMES), embed_dim=cfg["embed"],
                       hidden_dim=cfg["hidden"], dropout=cfg["dropout"])


def train_model(cfg: dict, data: Prepared, seed: int = 42, log: str | None = None):
    """ฝึก 1 ครั้งตาม cfg คืน (model, history, info)

    early_stopping=True  -> หยุดเมื่อ Val Macro F1 ไม่ดีขึ้น `patience` epoch และคืนน้ำหนักที่ดีที่สุด
    early_stopping=False -> ฝึกครบทุก epoch และใช้น้ำหนักของ epoch สุดท้าย (แบบไม่ได้จูน)
    """
    set_seed(seed)
    model = build_model(cfg, len(data.vocab))
    if cfg["optimizer"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    elif cfg["optimizer"] == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                              weight_decay=cfg["weight_decay"])
    else:
        raise ValueError(cfg["optimizer"])
    if cfg["scheduler"] == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    elif cfg["scheduler"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    else:
        sched = None
    crit = nn.CrossEntropyLoss(weight=data.class_w if cfg["class_weights"] else None)
    gen = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(data.train_ds, batch_size=cfg["batch"], shuffle=True, collate_fn=collate, generator=gen)

    hist = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_accuracy": [], "lr": []}
    best, best_state, best_epoch, wait = -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tot, n = 0.0, 0
        for x, lengths, y in train_dl:
            opt.zero_grad()
            loss = crit(model(x, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        y, p, vloss = predict(model, data.val_dl)
        m = metrics(y, p)
        hist["lr"].append(opt.param_groups[0]["lr"])
        hist["train_loss"].append(tot / n)
        hist["val_loss"].append(vloss)
        hist["val_macro_f1"].append(m["macro_f1"])
        hist["val_accuracy"].append(m["accuracy"])
        if log:
            print(f"[{log}] ep{epoch:02d} train_loss={tot/n:.4f} val_loss={vloss:.4f} "
                  f"val_acc={m['accuracy']:.4f} val_F1={m['macro_f1']:.4f} lr={hist['lr'][-1]:.2e}", flush=True)
        if sched is not None:
            sched.step(vloss) if cfg["scheduler"] == "plateau" else sched.step()
        if m["macro_f1"] > best:
            best, best_epoch, wait = m["macro_f1"], epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if cfg["early_stopping"] and wait >= cfg["patience"]:
                break
    if cfg["early_stopping"]:
        model.load_state_dict(best_state)
        used_epoch = best_epoch
    else:
        used_epoch = len(hist["train_loss"])
    y, p, _ = predict(model, data.val_dl)
    info = {"val": metrics(y, p), "used_epoch": used_epoch, "epochs_run": len(hist["train_loss"]),
            "train_seconds": round(time.time() - t0, 1)}
    return model, hist, info
