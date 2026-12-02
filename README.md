# Café Ledger — ระบบจัดการและจำแนกค่าใช้จ่ายอัจฉริยะสำหรับคาเฟ่ขนมหวาน

AI-Powered Expense Management and Categorization System for Dessert Cafés

ระบบอ่านใบเสร็จด้วย **OCR (Tesseract ไทย+อังกฤษ)** → ผู้ใช้ตรวจสอบ/แก้ไข → จำแนกหมวดค่าใช้จ่ายด้วย **โมเดล LSTM (PyTorch)** → บันทึกลง **SQLite** → สรุปผลบน **Dashboard / รายงาน** ผ่าน **FastAPI**

```
[อัปโหลดรูป] → POST /api/ocr ─► Tesseract ─► receipt_parser (ร้าน, วันที่, รายการ+ราคา, ยอดรวม)
                                                   │
[หน้าตรวจสอบ: ผู้ใช้แก้ไขได้ทุกช่อง] ◄──────────────┘
      │  POST /api/predict  ─► LSTM ─► หมวดหมู่ + ความมั่นใจ (top-3)
      ▼
POST /api/expenses/bulk ─► SQLite ─► GET /api/summary ─► Dashboard / Reports
```

## โครงสร้างโปรเจกต์

```
cafe-ledger/
├── frontend/              หน้าเว็บ (HTML/CSS/JS) — ธีม Minimal Café เดิม
├── backend/
│   ├── app/main.py        FastAPI: routes ทั้งหมด + เสิร์ฟหน้าเว็บ
│   ├── app/ocr.py         อ่านภาพด้วย Tesseract + ตรวจสอบไฟล์ภาพ
│   ├── app/receipt_parser.py  แยกชื่อร้าน วันที่ (รองรับ พ.ศ./เลขไทย) รายการ ราคา ยอดรวม
│   ├── app/classifier.py  โหลดโมเดล LSTM และทำนาย
│   ├── app/db.py          ฐานข้อมูล SQLite
│   └── seed_demo.py       เพิ่มข้อมูลจำลองสำหรับสาธิต
├── ml/
│   ├── build_dataset.py   สร้างชุดข้อมูลชื่อสินค้า + ป้ายกำกับ
│   ├── text.py            Preprocessing / Tokenization / Vocabulary
│   ├── model.py           Embedding → BiLSTM → Dropout → Fully Connected
│   ├── training.py        ส่วนกลาง: แบ่งข้อมูล, ลูปฝึก (optimizer/scheduler/early stopping), ตัวชี้วัด
│   ├── experiments.py     การทดลอง Model Tuning: Baseline → ปรับทีละขั้น → เทียบก่อน/หลังบน test
│   ├── train.py           ฝึกโมเดลสุดท้ายจาก best_config.json ที่ใช้ในระบบ + ประเมินผล
│   └── artifacts/         ไฟล์น้ำหนักโมเดล, metrics.json, กราฟ
├── data/expense_items.csv ชุดข้อมูลที่ใช้ฝึก
└── tests/                 ชุดทดสอบระบบ + ภาพใบเสร็จตัวอย่าง
```

## ติดตั้ง

1. Python 3.10+
2. Tesseract OCR พร้อมภาษาไทย
   - Windows: ติดตั้งจาก https://github.com/UB-Mannheim/tesseract/wiki แล้วเลือก *Thai* ใน Additional language data และเพิ่ม `C:\Program Files\Tesseract-OCR` เข้า PATH
   - macOS: `brew install tesseract tesseract-lang`
   - Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-tha`
   - ตรวจสอบ: `tesseract --list-langs` ต้องมี `tha` และ `eng`
3. ติดตั้งไลบรารี (แนะนำให้ใช้ virtual environment)
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## วิธีใช้งาน (รันทุกคำสั่งจากโฟลเดอร์ `cafe-ledger`)

```bash
# 1) (ข้ามได้ — มีไฟล์ให้แล้ว) สร้างชุดข้อมูล ทดลอง Tuning และฝึกโมเดลสุดท้าย
python -m ml.build_dataset
python -m ml.experiments                 # ~1 ชม. บน CPU → best_config.json + ตาราง/กราฟการทดลอง
python -m ml.train                       # ฝึกโมเดลที่ใช้ในระบบด้วย best_config.json
python -m ml.train --config baseline --out ml/artifacts/baseline     # (ไม่บังคับ) โมเดล Baseline
python -m ml.train --split stratified --out ml/artifacts/stratified   # (ไม่บังคับ) ผลเปรียบเทียบแบบสุ่ม

# 2) (ไม่บังคับ) ใส่ข้อมูลจำลองเพื่อสาธิต Dashboard
python -m backend.seed_demo

# 3) รันระบบ
uvicorn backend.app.main:app --reload
```

เปิด **http://127.0.0.1:8000** (หน้าเว็บ) และ **http://127.0.0.1:8000/docs** (เอกสาร API)
ทดลองอัปโหลด `tests/sample_receipt.png` ได้ทันที

ทดสอบระบบ: `python -m pytest -q`

## Deploy บน Railway (ได้ลิงก์ใช้งานผ่านเว็บ ไม่ต้องติดตั้งอะไรในเครื่อง)

โปรเจกต์มี `Dockerfile` ที่ติดตั้ง Tesseract ภาษาไทย/อังกฤษ และ PyTorch รุ่น CPU บนเซิร์ฟเวอร์ให้แล้ว Railway จะ build จากไฟล์นี้อัตโนมัติ

1. **นำโค้ดขึ้น GitHub:** สร้าง repo ใหม่ แล้ว push ไฟล์ในโฟลเดอร์ `cafe-ledger` (ให้ `Dockerfile` อยู่ที่รากของ repo) — ต้องมีไฟล์ `ml/artifacts/expense_lstm.pt` ขึ้นไปด้วย
2. **สร้าง Project บน Railway:** https://railway.com → *New Project* → *Deploy from GitHub repo* → เลือก repo นี้ Railway จะเจอ `Dockerfile` และเริ่ม build (ครั้งแรกประมาณ 5–10 นาที)
3. **สร้างลิงก์:** เปิด service → *Settings* → *Networking* → *Generate Domain* ถ้าระบบถามพอร์ต ให้ใช้พอร์ตที่เห็นใน *Deploy Logs* บรรทัด `Uvicorn running on http://0.0.0.0:<พอร์ต>`
4. **ตรวจสอบ:** เปิด `https://<โดเมน>/api/health` ต้องเห็น `"model":{"ready":true` และ `"ocr":{"ready":true` แล้วเปิด `https://<โดเมน>/` เพื่อใช้งาน

ตัวแปรที่ตั้งค่าได้ใน *Variables* (ไม่บังคับ)

| ตัวแปร | ค่าเริ่มต้น | ความหมาย |
|---|---|---|
| `CAFE_SEED_DEMO` | `1` | ใส่ข้อมูลจำลองอัตโนมัติเมื่อฐานข้อมูลว่าง (ตั้ง `0` เพื่อปิด) |
| `CAFE_DB_PATH` | `/data/cafe_ledger.db` | ตำแหน่งไฟล์ฐานข้อมูล |

ข้อควรรู้
- **RAM:** ระบบใช้ประมาณ 0.6 GB หลังโหลดโมเดลและอ่าน OCR ซึ่ง**เกินขีดจำกัด 0.5 GB ของแพ็กเกจ Free** — ใช้ช่วง Trial (30 วันแรก) หรือแพ็กเกจ Hobby
- **ข้อมูลไม่ถาวร:** ถ้าไม่ได้ต่อ Volume ฐานข้อมูลจะถูกล้างทุกครั้งที่ deploy ใหม่/รีสตาร์ท (จะมีข้อมูลจำลองกลับมาเอง) ถ้าต้องการเก็บถาวรให้เพิ่ม *Volume* ที่ mount path `/data`
- **ไม่มีระบบล็อกอิน:** ใครมีลิงก์ก็เพิ่ม/แก้/ลบรายการได้ เหมาะสำหรับเดโม
- ทดสอบ container ในเครื่องได้ด้วย `docker build -t cafe-ledger .` แล้ว `docker run -p 8000:8000 cafe-ledger`

## API

| Method | Path | หน้าที่ |
|---|---|---|
| GET | `/api/health` | สถานะ OCR / โมเดล |
| POST | `/api/ocr` | อัปโหลดรูป (multipart `file`) → ข้อความ + ร้าน วันที่ รายการ ยอดรวม |
| POST | `/api/parse-text` | แยกข้อมูลจากข้อความ OCR ภายนอก (เช่น ไฟล์ข้อความของ SROIE) |
| POST | `/api/predict` | `{"names": [...]}` → หมวดหมู่ + ความมั่นใจ + top-3 |
| GET | `/api/expenses?q=&category=&month=YYYY-MM&limit=` | ค้นหา/กรองรายการ |
| POST | `/api/expenses`, `/api/expenses/bulk` | บันทึกรายการเดียว / ทั้งใบเสร็จ |
| PUT / DELETE | `/api/expenses/{id}` | แก้ไข / ลบ |
| GET | `/api/summary?month=YYYY-MM` | ยอดรวม รายวัน รายเดือน ตามหมวด |
| GET | `/api/model` | ผลประเมินโมเดล + อัตราที่ผู้ใช้ยอมรับหมวดที่ AI ทำนาย |

## โมเดลและผลการประเมิน

- **Tokenization:** ระดับตัวอักษร (character-level) เพราะภาษาไทยไม่เว้นวรรค และทนต่อตัวสะกดผิดจาก OCR, แทนตัวเลขทั้งหมดด้วย `0`
- **โครงสร้าง:** Embedding(64) → BiLSTM(128) → Dropout → Linear(5)
- **การแบ่งข้อมูล:** 70:15:15 แบบ *group split* = สินค้าพื้นฐานเดียวกันจะไม่อยู่ทั้งในชุดฝึกและชุดทดสอบ (วัดการจำแนกสินค้าที่ไม่เคยเห็น)
- **ตัวชี้วัดหลัก:** Macro F1-score

### Model Tuning & Optimization (`python -m ml.experiments`)

เริ่มจาก **Baseline = LSTM ก่อน Tuning** (Adam lr 1e-3, batch 32, 20 epoch ใช้ epoch สุดท้าย, ไม่มี dropout/L2/class weights/early stopping)
แล้วปรับทีละขั้น ทุกค่ารัน 3 seeds เลือกด้วย Val Macro F1 (เปลี่ยนเมื่อดีขึ้น ≥ 0.005) และใช้ชุด test ครั้งเดียวตอนจบ

| ขั้น | ที่ทดลอง | ผล (Val Macro F1) | เลือก |
|---|---|---|---|
| A. Early Stopping | ใช้ epoch สุดท้าย vs early stopping (patience 4) | 0.689 → **0.708** | Early stopping |
| B. Optimizer & LR | Adam {5e-4, 1e-3, 2e-3, 5e-3, 1e-2} vs SGD+Momentum 0.9 {0.01, 0.05, 0.1} | Adam 5e-3 = **0.741**, SGD ดีสุด 0.694 | **Adam lr 5e-3** |
| C. LR Scheduling | คงที่ vs ReduceLROnPlateau vs Cosine | 0.741 / 0.733 / 0.741 (SD สูง) | คงที่ |
| D. Regularization | Dropout {0, 0.3, 0.5}, L2 {0, 1e-5, 1e-4}, class weights | ไม่มีค่าใดดีกว่า 0.741 | ไม่ใช้ |
| E. Batch Size | 32 / 64 / 128 | **0.741** / 0.722 / 0.715 | 32 |

**ก่อน vs หลัง Tuning (ชุด test 742 รายการ, mean ± SD 3 seeds)**

| ตัวชี้วัด | Baseline (ก่อน) | Final (หลัง) | เปลี่ยนแปลง |
|---|---|---|---|
| Macro F1 | 0.709 ± 0.001 | **0.749 ± 0.005** | +0.041 |
| Accuracy | 0.711 ± 0.002 | 0.753 ± 0.006 | +0.042 |

ข้อสังเกตสำหรับรายงาน
- Baseline overfit ชัดเจน: train loss → 0 แต่ validation loss เพิ่มจาก ~0.8 เป็น ~1.6 (`before_after_tuning.png`) — **early stopping** แก้ปัญหานี้และเป็นตัวช่วยหลัก
- **Adam ดีกว่า SGD+Momentum ทุกค่า LR ที่ลอง** และลู่เข้าเร็วกว่า (~5 vs 12–18 epoch) — lr 5e-3 เป็นจุดสูงสุดจริง (1e-2 ลดลงเหลือ 0.706)
- Dropout/L2/class weights ไม่ช่วยเพิ่ม เพราะ early stopping หยุดก่อน overfit อยู่แล้ว และข้อมูลไม่ได้ไม่สมดุลมาก
- ผลละเอียดทุกการทดลอง: `ml/artifacts/experiments.md`, กราฟ `tuning_stages.png`, `optimizer_comparison.png`

**โมเดลที่ใช้ในระบบ** (`python -m ml.train`, seed 42): test Macro F1 = 0.746 • เทียบ stratified split (สินค้าที่เคยเห็น ต่างยี่ห้อ/ขนาด) ได้สูงกว่ามาก — ไม่ควรใช้เป็นตัวเลขหลัก

ผลยังต่ำกว่าเป้าหมาย 0.80 หมวดที่สับสนกันมากที่สุดคือ *วัตถุดิบทำขนม ↔ เครื่องดื่ม/ทำความสะอาด/อื่น ๆ* (เช่น นม ช็อกโกแลต ใช้ได้ทั้งสองแบบ) — การ tuning เพิ่มได้ราว +0.04 ส่วนที่เหลือต้องแก้ที่ข้อมูล (ดูข้อจำกัดด้านล่าง)

### ข้อจำกัดที่ต้องระบุในรายงาน

- **ชุดข้อมูลเป็นข้อมูลสังเคราะห์** — สร้างจากรายการสินค้าพื้นฐานประมาณ 330 รายการ ผสมยี่ห้อ ขนาด จำนวน และสัญญาณรบกวนแบบ OCR (`ml/build_dataset.py`) ยังไม่ได้ใช้ชุดข้อมูล Kaggle ตาม Proposal เพราะต้องดาวน์โหลดและคัดเลือก/ติดป้ายกำกับเอง
  - ยี่ห้อถูกผูกกับหมวด (เช่น Monin → เครื่องดื่ม) ซึ่งพบได้จริงในใบเสร็จ แต่ทำให้ผลบนข้อมูลสังเคราะห์อาจดีกว่าข้อมูลจริง
  - **ผล stratified สูงเพราะชุดทดสอบมีสินค้าที่โมเดลเคยเห็นแล้ว** ไม่ควรรายงานเป็นตัวเลขหลัก
- **วิธีเพิ่มข้อมูลจริง:** สร้าง `data/extra_labeled.csv` (คอลัมน์ `name,category` และ `group` ถ้ามี) จากใบเสร็จจริงของร้าน หรือรายการที่คัดจาก Retail Products Classification แล้วรัน `build_dataset` + `train` ใหม่ — ในหน้าเว็บกด **ประสิทธิภาพโมเดล** จะเห็นผลใหม่หลังรีสตาร์ทเซิร์ฟเวอร์ (หรือ `POST /api/model/reload`)
- **OCR:** Tesseract อ่านภาษาไทยได้ แต่มักผิดที่สระ/วรรณยุกต์ และหน่วย (เช่น `12oz` → `1202`) ภาพถ่ายจริงที่เอียง/มืดจะแม่นยำน้อยกว่าภาพตัวอย่าง ระบบจึงบังคับให้ผู้ใช้ตรวจสอบก่อนบันทึก และแจ้งเตือนเมื่อยอดรวมรายการไม่ตรงกับยอดในใบเสร็จ
- **Receipt parser** ใช้กฎ (regex) อาจต้องปรับตามรูปแบบใบเสร็จของร้านค้าที่ใช้จริง (`backend/app/receipt_parser.py`)
- เป็นต้นแบบ: ยังไม่มีระบบยืนยันตัวตน และไม่ได้จัดทำบัญชีเต็มรูปแบบตามขอบเขต Proposal

## การทดสอบระบบ (Proposal 3.3)

`tests/test_system.py` ครอบคลุม: OCR อ่านใบเสร็จตัวอย่างได้ • ปฏิเสธไฟล์ที่ไม่ใช่รูป • หมวดที่ API ส่งคืนตรงกับผลโมเดล • รายการที่บันทึกมีวันที่/จำนวนเงิน/หมวดตรงกับที่ยืนยัน • ยอดใน Dashboard คำนวณจากฐานข้อมูลถูกต้อง • สรุปรายวัน/รายเดือน/ตามหมวด • แก้ไข/ลบ • การตรวจสอบข้อมูลนำเข้า
