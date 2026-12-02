# Model Tuning & Optimization — ผลการทดลอง

ข้อมูล: group split 70:15:15 (train 3471 / val 742 / test 742) • seeds [42, 7, 2024] • เลือกค่าเมื่อ Val Macro F1 ดีขึ้น ≥ 0.005


## A. Early Stopping

| การตั้งค่า | Val Macro F1 (mean ± SD) | Val Acc | Epoch ที่ใช้ | เวลา/รอบ (s) | เลือก |
|---|---|---|---|---|---|
| Baseline: 20 epoch, ใช้ epoch สุดท้าย (ค่าปัจจุบัน) | 0.6886 ± 0.0134 | 0.6797 | 20.0 | 94 |  |
| Early stopping (สูงสุด 30 epoch, patience 4) | 0.7083 ± 0.0123 | 0.6999 | 6.7 | 51 | ✓ |

## B. Optimizer & Learning Rate

| การตั้งค่า | Val Macro F1 (mean ± SD) | Val Acc | Epoch ที่ใช้ | เวลา/รอบ (s) | เลือก |
|---|---|---|---|---|---|
| Adam lr=0.001 (ค่าปัจจุบัน) | 0.7083 ± 0.0123 | 0.6999 | 6.7 | 51 |  |
| Adam lr=5e-4 | 0.6809 ± 0.0083 | 0.6743 | 7.0 | 51 |  |
| Adam lr=2e-3 | 0.7297 ± 0.0047 | 0.7273 | 8.7 | 57 |  |
| Adam lr=5e-3 | 0.7408 ± 0.0043 | 0.7381 | 5.0 | 41 | ✓ |
| Adam lr=1e-2 | 0.7062 ± 0.0076 | 0.7084 | 3.3 | 36 |  |
| SGD+Momentum 0.9 lr=0.01 | 0.6633 ± 0.0148 | 0.6649 | 18.3 | 102 |  |
| SGD+Momentum 0.9 lr=0.05 | 0.6939 ± 0.0082 | 0.6959 | 12.0 | 72 |  |
| SGD+Momentum 0.9 lr=0.1 | 0.6835 ± 0.0122 | 0.6860 | 9.3 | 62 |  |

## C. Learning Rate Scheduling

| การตั้งค่า | Val Macro F1 (mean ± SD) | Val Acc | Epoch ที่ใช้ | เวลา/รอบ (s) | เลือก |
|---|---|---|---|---|---|
| LR คงที่ (ค่าปัจจุบัน) | 0.7408 ± 0.0043 | 0.7381 | 5.0 | 41 | ✓ |
| ReduceLROnPlateau (×0.5) | 0.7330 ± 0.0094 | 0.7296 | 10.0 | 68 |  |
| Cosine Annealing | 0.7409 ± 0.0173 | 0.7399 | 7.0 | 51 |  |

## D1. Regularization: Dropout

| การตั้งค่า | Val Macro F1 (mean ± SD) | Val Acc | Epoch ที่ใช้ | เวลา/รอบ (s) | เลือก |
|---|---|---|---|---|---|
| Dropout 0 (ค่าปัจจุบัน) | 0.7408 ± 0.0043 | 0.7381 | 5.0 | 41 | ✓ |
| Dropout 0.3 | 0.7299 ± 0.0184 | 0.7296 | 5.0 | 41 |  |
| Dropout 0.5 | 0.7347 ± 0.0098 | 0.7327 | 7.0 | 52 |  |

## D2. Regularization: L2 (weight decay)

| การตั้งค่า | Val Macro F1 (mean ± SD) | Val Acc | Epoch ที่ใช้ | เวลา/รอบ (s) | เลือก |
|---|---|---|---|---|---|
| weight decay 0 (ค่าปัจจุบัน) | 0.7408 ± 0.0043 | 0.7381 | 5.0 | 41 | ✓ |
| weight decay 1e-05 | 0.7284 ± 0.0034 | 0.7300 | 5.3 | 42 |  |
| weight decay 0.0001 | 0.7323 ± 0.0023 | 0.7318 | 7.3 | 51 |  |

## D3. Class Weights (ข้อมูลไม่สมดุล)

| การตั้งค่า | Val Macro F1 (mean ± SD) | Val Acc | Epoch ที่ใช้ | เวลา/รอบ (s) | เลือก |
|---|---|---|---|---|---|
| ไม่ใช้ class weights (ค่าปัจจุบัน) | 0.7408 ± 0.0043 | 0.7381 | 5.0 | 41 | ✓ |
| ใช้ class weights | 0.7321 ± 0.0139 | 0.7282 | 7.7 | 54 |  |

## E. Batch Size

| การตั้งค่า | Val Macro F1 (mean ± SD) | Val Acc | Epoch ที่ใช้ | เวลา/รอบ (s) | เลือก |
|---|---|---|---|---|---|
| Batch 32 (ค่าปัจจุบัน) | 0.7408 ± 0.0043 | 0.7381 | 5.0 | 41 | ✓ |
| Batch 64 | 0.7221 ± 0.0098 | 0.7183 | 7.3 | 44 |  |
| Batch 128 | 0.7154 ± 0.0055 | 0.7147 | 9.3 | 43 |  |

## ก่อน vs หลัง Tuning (ชุด test, mean ± SD)

| ตัวชี้วัด | Baseline (ก่อน) | Final (หลัง) | เปลี่ยนแปลง |
|---|---|---|---|
| Macro F1 | 0.7085 ± 0.0010 | 0.7494 ± 0.0053 | +0.0408 |
| Accuracy | 0.7107 ± 0.0017 | 0.7529 ± 0.0061 | +0.0422 |
| Macro Precision | 0.7047 ± 0.0031 | 0.7443 ± 0.0096 | +0.0396 |
| Macro Recall | 0.7180 ± 0.0028 | 0.7617 ± 0.0022 | +0.0438 |

## การตั้งค่าสุดท้าย

```json
{
  "embed": 64,
  "hidden": 128,
  "optimizer": "adam",
  "lr": 0.005,
  "momentum": 0.0,
  "batch": 32,
  "epochs": 30,
  "scheduler": "none",
  "dropout": 0.0,
  "weight_decay": 0.0,
  "class_weights": false,
  "early_stopping": true,
  "patience": 4
}
```

## การตั้งค่า Baseline

```json
{
  "embed": 64,
  "hidden": 128,
  "optimizer": "adam",
  "lr": 0.001,
  "momentum": 0.0,
  "batch": 32,
  "epochs": 20,
  "scheduler": "none",
  "dropout": 0.0,
  "weight_decay": 0.0,
  "class_weights": false,
  "early_stopping": false,
  "patience": 4
}
```