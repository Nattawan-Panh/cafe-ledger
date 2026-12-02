"""การทดลอง Model Tuning & Optimization (หลักฐานสำหรับ Final Report)

เริ่มจาก Baseline = LSTM ก่อน Tuning แล้วปรับทีละขั้น (greedy, stage-wise):
  A. Early Stopping
  B. Optimizer & Learning Rate (Adam vs SGD+Momentum หลายค่า LR)
  C. Learning Rate Scheduling (คงที่ vs ReduceLROnPlateau vs Cosine)
  D. Regularization (Dropout, L2 weight decay, Class weights)
  E. Batch Size

กติกา
- ทุกการทดลองใช้ข้อมูลแบ่งชุดเดียวกัน (group split 70:15:15, split seed 42)
- แต่ละค่ารัน 3 seeds รายงานค่าเฉลี่ย ± SD ของ Val Macro F1
- เลือกค่าด้วยชุด validation เท่านั้น: เปลี่ยนจากค่าปัจจุบันเมื่อดีขึ้นอย่างน้อย MIN_GAIN
  (กันการเลือกตามความผันผวนของการสุ่ม)
- ชุด test ใช้ครั้งเดียวตอนจบ เพื่อเทียบ Baseline (ก่อน) กับ Final (หลัง)

usage: python -m ml.experiments [--seeds 42,7,2024] [--fresh]
ผลลัพธ์: ml/artifacts/experiments.json, experiments.md, best_config.json และกราฟ *.png
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time

from ml.training import ART, BASELINE_CONFIG, Prepared, load_data, metrics, predict, train_model

MIN_GAIN = 0.005
CACHE = ART / "experiments_cache.json"


def key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True)


class Runner:
    def __init__(self, data: Prepared, seeds: list[int], fresh: bool):
        self.data, self.seeds = data, seeds
        self.cache = {} if fresh or not CACHE.exists() else json.loads(CACHE.read_text(encoding="utf-8"))

    def run(self, cfg: dict, label: str) -> dict:
        k = key(cfg) + str(self.seeds)
        if k not in self.cache:
            vals, hist42 = [], None
            for s in self.seeds:
                _, hist, info = train_model(cfg, self.data, seed=s)
                vals.append(info)
                if s == self.seeds[0]:
                    hist42 = hist
            f1 = [v["val"]["macro_f1"] for v in vals]
            self.cache[k] = {
                "val_f1_mean": st.mean(f1), "val_f1_sd": st.pstdev(f1) if len(f1) > 1 else 0.0,
                "val_acc_mean": st.mean(v["val"]["accuracy"] for v in vals),
                "used_epoch_mean": st.mean(v["used_epoch"] for v in vals),
                "seconds_mean": st.mean(v["train_seconds"] for v in vals),
                "history_seed0": hist42,
            }
            CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        r = self.cache[k]
        print(f"  {label:<34} val F1 = {r['val_f1_mean']:.4f} ± {r['val_f1_sd']:.4f}  "
              f"epoch≈{r['used_epoch_mean']:.1f}  {r['seconds_mean']:.0f}s", flush=True)
        return {"label": label, "config": cfg, **r}


def stage(runner, name, current, current_label, candidates, rows):
    """รันค่าที่ต้องการเทียบ แล้วเลือกค่าที่ดีที่สุด (ต้องดีกว่าค่าปัจจุบัน >= MIN_GAIN)"""
    print(f"\n== {name}")
    results = [runner.run(current, current_label + " (ค่าปัจจุบัน)")]
    results += [runner.run({**current, **change}, label) for label, change in candidates]
    best = max(results, key=lambda r: r["val_f1_mean"])
    chosen = best if best["val_f1_mean"] - results[0]["val_f1_mean"] >= MIN_GAIN else results[0]
    for r in results:
        rows.append({"stage": name, "label": r["label"], "chosen": r is chosen,
                     **{k: v for k, v in r.items() if k not in ("label",)}})
    print(f"  -> เลือก: {chosen['label']}")
    return chosen["config"], chosen["label"].replace(" (ค่าปัจจุบัน)", "")


def evaluate_test(cfg, data, seeds):
    out = []
    for s in seeds:
        model, hist, info = train_model(cfg, data, seed=s)
        y, p, _ = predict(model, data.test_dl)
        out.append({"seed": s, **metrics(y, p), "history": hist})
    agg = {m: {"mean": st.mean(o[m] for o in out), "sd": st.pstdev([o[m] for o in out])}
           for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
    return agg, out[0]["history"]


def plots(rows, before_hist, after_hist, final_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) ผลทุกการทดลองแยกตามขั้น
    stages = list(dict.fromkeys(r["stage"] for r in rows))
    fig, axes = plt.subplots(len(stages), 1, figsize=(9, 1.0 + 0.42 * len(rows)),
                             gridspec_kw={"height_ratios": [sum(r["stage"] == s for r in rows) for s in stages]})
    for ax, s in zip(axes, stages):
        rs = [r for r in rows if r["stage"] == s]
        names = [r["config_short"] for r in rs]
        ax.barh(names, [r["val_f1_mean"] for r in rs], xerr=[r["val_f1_sd"] for r in rs],
                color=["#72533e" if r["chosen"] else "#cdb9a5" for r in rs], capsize=3)
        ax.set_xlim(min(r["val_f1_mean"] for r in rows) - 0.05, max(r["val_f1_mean"] for r in rows) + 0.03)
        ax.invert_yaxis()
        ax.set_title(s, fontsize=10, loc="left")
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("Validation Macro F1 (mean ± SD, 3 seeds) — dark = chosen")
    fig.tight_layout()
    fig.savefig(ART / "tuning_stages.png", dpi=130)
    plt.close(fig)

    # 2) Adam vs SGD (ค่า LR ที่ดีที่สุดของแต่ละตัว)
    opt_rows = [r for r in rows if r["stage"].startswith("B.")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name in ("adam", "sgd"):
        rs = [r for r in opt_rows if r["config"]["optimizer"] == name]
        if not rs:
            continue
        b = max(rs, key=lambda r: r["val_f1_mean"])
        h = b["history_seed0"]
        lbl = f"{name.upper()} lr={b['config']['lr']:g}"
        ax[0].plot(h["train_loss"], label=f"{lbl} train")
        ax[0].plot(h["val_loss"], "--", label=f"{lbl} val")
        ax[1].plot(h["val_macro_f1"], label=lbl)
    ax[0].set_title("Loss: best Adam vs best SGD+Momentum")
    ax[1].set_title("Validation Macro F1")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ART / "optimizer_comparison.png", dpi=130)
    plt.close(fig)

    # 3) ก่อน vs หลัง Tuning
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for h, lbl, c in ((before_hist, "Baseline (before)", "#b08b6e"), (after_hist, "Tuned (after)", "#4f6b4a")):
        ax[0].plot(h["train_loss"], color=c, label=f"{lbl} train")
        ax[0].plot(h["val_loss"], "--", color=c, label=f"{lbl} val")
        ax[1].plot(h["val_macro_f1"], color=c, label=lbl)
    ax[0].set_title("Loss — overfitting check")
    ax[1].set_title("Validation Macro F1")
    ax[1].axhline(0.8, color="gray", lw=0.8, ls=":")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ART / "before_after_tuning.png", dpi=130)
    plt.close(fig)


def write_markdown(result):
    L = ["# Model Tuning & Optimization — ผลการทดลอง", "",
         f"ข้อมูล: group split 70:15:15 (train {result['split']['train']} / val {result['split']['val']} / test {result['split']['test']}) "
         f"• seeds {result['seeds']} • เลือกค่าเมื่อ Val Macro F1 ดีขึ้น ≥ {MIN_GAIN}", ""]
    cur = None
    for r in result["runs"]:
        if r["stage"] != cur:
            cur = r["stage"]
            L += ["", f"## {cur}", "", "| การตั้งค่า | Val Macro F1 (mean ± SD) | Val Acc | Epoch ที่ใช้ | เวลา/รอบ (s) | เลือก |",
                  "|---|---|---|---|---|---|"]
        L.append(f"| {r['label']} | {r['val_f1_mean']:.4f} ± {r['val_f1_sd']:.4f} | {r['val_acc_mean']:.4f} | "
                 f"{r['used_epoch_mean']:.1f} | {r['seconds_mean']:.0f} | {'✓' if r['chosen'] else ''} |")
    b, a = result["test_before"], result["test_after"]
    L += ["", "## ก่อน vs หลัง Tuning (ชุด test, mean ± SD)", "",
          "| ตัวชี้วัด | Baseline (ก่อน) | Final (หลัง) | เปลี่ยนแปลง |", "|---|---|---|---|"]
    for m, n in (("macro_f1", "Macro F1"), ("accuracy", "Accuracy"), ("macro_precision", "Macro Precision"), ("macro_recall", "Macro Recall")):
        L.append(f"| {n} | {b[m]['mean']:.4f} ± {b[m]['sd']:.4f} | {a[m]['mean']:.4f} ± {a[m]['sd']:.4f} | {a[m]['mean'] - b[m]['mean']:+.4f} |")
    L += ["", "## การตั้งค่าสุดท้าย", "", "```json", json.dumps(result["final_config"], indent=2), "```",
          "", "## การตั้งค่า Baseline", "", "```json", json.dumps(result["baseline_config"], indent=2), "```"]
    (ART / "experiments.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,7,2024")
    ap.add_argument("--fresh", action="store_true", help="ไม่ใช้ผลที่บันทึกไว้ (รันใหม่ทั้งหมด)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    ART.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = Prepared(load_data())
    runner = Runner(data, seeds, args.fresh)
    rows: list[dict] = []
    cur = dict(BASELINE_CONFIG)

    cur, lbl = stage(runner, "A. Early Stopping", cur, "Baseline: 20 epoch, ใช้ epoch สุดท้าย", [
        ("Early stopping (สูงสุด 30 epoch, patience 4)", {"early_stopping": True, "epochs": 30}),
    ], rows)
    cur, lbl = stage(runner, "B. Optimizer & Learning Rate", cur, f"Adam lr={cur['lr']:g}", [
        ("Adam lr=5e-4", {"optimizer": "adam", "lr": 5e-4, "momentum": 0.0}),
        ("Adam lr=2e-3", {"optimizer": "adam", "lr": 2e-3, "momentum": 0.0}),
        ("Adam lr=5e-3", {"optimizer": "adam", "lr": 5e-3, "momentum": 0.0}),
        ("Adam lr=1e-2", {"optimizer": "adam", "lr": 1e-2, "momentum": 0.0}),
        ("SGD+Momentum 0.9 lr=0.01", {"optimizer": "sgd", "lr": 0.01, "momentum": 0.9}),
        ("SGD+Momentum 0.9 lr=0.05", {"optimizer": "sgd", "lr": 0.05, "momentum": 0.9}),
        ("SGD+Momentum 0.9 lr=0.1", {"optimizer": "sgd", "lr": 0.1, "momentum": 0.9}),
    ], rows)
    cur, lbl = stage(runner, "C. Learning Rate Scheduling", cur, "LR คงที่", [
        ("ReduceLROnPlateau (×0.5)", {"scheduler": "plateau"}),
        ("Cosine Annealing", {"scheduler": "cosine"}),
    ], rows)
    cur, lbl = stage(runner, "D1. Regularization: Dropout", cur, f"Dropout {cur['dropout']:g}", [
        (f"Dropout {d:g}", {"dropout": d}) for d in (0.0, 0.3, 0.5) if d != cur["dropout"]
    ], rows)
    cur, lbl = stage(runner, "D2. Regularization: L2 (weight decay)", cur, f"weight decay {cur['weight_decay']:g}", [
        (f"weight decay {w:g}", {"weight_decay": w}) for w in (0.0, 1e-5, 1e-4) if w != cur["weight_decay"]
    ], rows)
    cur, lbl = stage(runner, "D3. Class Weights (ข้อมูลไม่สมดุล)", cur, "ไม่ใช้ class weights", [
        ("ใช้ class weights", {"class_weights": True}),
    ], rows)
    cur, lbl = stage(runner, "E. Batch Size", cur, f"Batch {cur['batch']}", [
        (f"Batch {b}", {"batch": b}) for b in (32, 64, 128) if b != cur["batch"]
    ], rows)

    for r in rows:
        r["config_short"] = r["label"].replace(" (ค่าปัจจุบัน)", " *")
    print("\n== ประเมินบนชุด test (ครั้งเดียว): Baseline vs Final")
    before, before_hist = evaluate_test(BASELINE_CONFIG, data, seeds)
    after, after_hist = evaluate_test(cur, data, seeds)
    print(f"  Baseline test Macro F1 = {before['macro_f1']['mean']:.4f} ± {before['macro_f1']['sd']:.4f}")
    print(f"  Final    test Macro F1 = {after['macro_f1']['mean']:.4f} ± {after['macro_f1']['sd']:.4f}")

    result = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": seeds, "min_gain": MIN_GAIN,
        "split": {"method": "group 70:15:15", "train": len(data.train_df), "val": len(data.val_df), "test": len(data.test_df)},
        "baseline_config": BASELINE_CONFIG, "final_config": cur,
        "runs": [{k: v for k, v in r.items() if k != "history_seed0"} for r in rows],
        "test_before": before, "test_after": after,
        "curves": {"before": before_hist, "after": after_hist},
        "minutes": round((time.time() - t0) / 60, 1),
    }
    plots(rows, before_hist, after_hist, lbl)
    (ART / "experiments.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (ART / "best_config.json").write_text(json.dumps(cur, indent=2), encoding="utf-8")
    write_markdown(result)
    print(f"\nเสร็จใน {result['minutes']} นาที -> {ART}/experiments.md")


if __name__ == "__main__":
    main()
