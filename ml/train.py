"""ฝึกโมเดลสุดท้ายสำหรับใช้งานในระบบ และประเมินผลบนชุดทดสอบ

ใช้การตั้งค่าจาก ml/artifacts/best_config.json (ผลจาก `python -m ml.experiments`)
ถ้ายังไม่มีไฟล์ หรือระบุ --config baseline จะใช้ค่า Baseline (LSTM ก่อน Tuning)

ขั้นตอน (ตาม Proposal 3.2):
 1. แบ่งข้อมูล 70:15:15 (group split ตามสินค้าพื้นฐาน)
 2-3. ฝึกบน train, ใช้ validation สำหรับ early stopping / เลือก epoch
 6. ประเมินบน test set ซึ่งไม่ถูกใช้ระหว่างฝึก/เลือกโมเดล
 7. บันทึก Confusion Matrix, กราฟการฝึก และตัวอย่างที่ทำนายผิด

usage: python -m ml.train [--config best|baseline|path.json] [--split group|stratified] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from ml.categories import CATEGORY_NAMES
from ml.training import ART, BASELINE_CONFIG, Prepared, load_data, metrics, predict, train_model


def resolve_config(arg: str) -> tuple[dict, str]:
    if arg == "baseline":
        return dict(BASELINE_CONFIG), "baseline"
    path = ART / "best_config.json" if arg == "best" else Path(arg)
    if path.exists():
        return {**BASELINE_CONFIG, **json.loads(path.read_text(encoding="utf-8"))}, path.name
    print(f"ไม่พบ {path} — ใช้ค่า Baseline (รัน python -m ml.experiments เพื่อหา config ที่ดีที่สุด)")
    return dict(BASELINE_CONFIG), "baseline"


def plot(hist, cm, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train_loss"], label="train")
    ax[0].plot(hist["val_loss"], "--", label="validation")
    ax[0].set_title("Loss")
    ax[1].plot(hist["val_macro_f1"], label="val Macro F1")
    ax[1].plot(hist["val_accuracy"], ":", label="val Accuracy")
    ax[1].axhline(0.8, color="gray", lw=0.8, ls=":")
    ax[1].set_title("Validation metrics")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=130)
    plt.close(fig)

    labels = ["baking", "drink", "packaging", "cleaning", "other"]
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Oranges")
    ax.set_xticks(range(len(labels)), labels, rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=9)
    ax.set_title("Confusion Matrix (test)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="best", help="best | baseline | path/to/config.json")
    ap.add_argument("--split", choices=["group", "stratified"], default="group")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ART))
    args = ap.parse_args()

    cfg, cfg_name = resolve_config(args.config)
    data = Prepared(load_data(), method=args.split)
    print(f"config={cfg_name} split={args.split} train={len(data.train_df)} val={len(data.val_df)} test={len(data.test_df)}")
    model, hist, info = train_model(cfg, data, seed=args.seed, log="train")

    y, p, _ = predict(model, data.test_dl)
    test_m = metrics(y, p)
    labels = list(range(len(CATEGORY_NAMES)))
    cm = confusion_matrix(y, p, labels=labels)
    report = classification_report(y, p, labels=labels, target_names=CATEGORY_NAMES, output_dict=True, zero_division=0)
    errors = [{"name": data.test_df["name"][i], "actual": CATEGORY_NAMES[y[i]], "predicted": CATEGORY_NAMES[p[i]]}
              for i in np.where(y != p)[0][:30]]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config, "vocab": data.vocab.itos,
                "categories": CATEGORY_NAMES, "optimizer": cfg["optimizer"], "train_config": cfg},
               out / "expense_lstm.pt")
    summary = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config_source": cfg_name,
        "config": cfg,
        "split": {"train": len(data.train_df), "val": len(data.val_df), "test": len(data.test_df),
                  "method": f"{args.split} 70:15:15"},
        "vocab_size": len(data.vocab),
        "chosen_optimizer": cfg["optimizer"],
        "val": info["val"], "used_epoch": info["used_epoch"], "train_seconds": info["train_seconds"],
        "test": test_m,
        "target_macro_f1": 0.80,
        "per_class": {c: {k: report[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in CATEGORY_NAMES},
        "confusion_matrix": cm.tolist(),
        "labels": CATEGORY_NAMES,
        "history": hist,
        "error_samples": errors,
    }
    (out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(hist, cm, out)
    print("TEST:", {k: round(v, 4) for k, v in test_m.items()})
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
