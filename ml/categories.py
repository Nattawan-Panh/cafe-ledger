"""หมวดหมู่ค่าใช้จ่าย — ใช้ร่วมกันทั้งการฝึกโมเดล, Backend และ Frontend"""

CATEGORIES = [
    {"key": "baking", "name": "วัตถุดิบทำขนม", "color": "#a98a6a", "bg": "#f2e9de"},
    {"key": "drink", "name": "วัตถุดิบเครื่องดื่ม", "color": "#8caa98", "bg": "#eaf2ec"},
    {"key": "packaging", "name": "บรรจุภัณฑ์", "color": "#c5a8a4", "bg": "#f6e9e7"},
    {"key": "cleaning", "name": "อุปกรณ์ทำความสะอาด", "color": "#a5a8c1", "bg": "#eeeff6"},
    {"key": "other", "name": "อื่น ๆ", "color": "#c9b27e", "bg": "#f8f0db"},
]

CATEGORY_NAMES = [c["name"] for c in CATEGORIES]
NAME_TO_INDEX = {n: i for i, n in enumerate(CATEGORY_NAMES)}
KEY_TO_NAME = {c["key"]: c["name"] for c in CATEGORIES}
