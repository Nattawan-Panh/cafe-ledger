"""สร้างชุดข้อมูลตั้งต้น (seed dataset) ชื่อรายการสินค้า + ป้ายกำกับหมวดหมู่

ข้อมูลนี้ "สังเคราะห์" จากรายการสินค้าพื้นฐานของคาเฟ่ขนมหวาน (ไทย/อังกฤษ) ผสมยี่ห้อ ขนาด
จำนวน และสัญญาณรบกวนแบบ OCR เพื่อให้มีข้อมูลเริ่มต้นสำหรับฝึก/ทดสอบระบบ
ควรเพิ่มข้อมูลจริงจากใบเสร็จของร้าน หรือข้อมูลที่คัดจาก Kaggle (Retail Products
Classification) ลงใน data/extra_labeled.csv (คอลัมน์ name,category) แล้วรันใหม่

แต่ละแถวมี `group` = รายการสินค้าพื้นฐาน ใช้แบ่ง train/val/test แบบ group split
เพื่อให้ชุดทดสอบมีสินค้าที่โมเดลไม่เคยเห็นจริง ๆ (ลดการวัดผลที่สูงเกินจริง)

usage: python -m ml.build_dataset [--per-item 14] [--seed 42]
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from ml.categories import CATEGORY_NAMES, KEY_TO_NAME

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

BASE_ITEMS: dict[str, list[tuple[str, str]]] = {
    "baking": [
        ("แป้งเค้ก", "cake flour"), ("แป้งสาลีอเนกประสงค์", "all purpose flour"),
        ("แป้งขนมปัง", "bread flour"), ("แป้งข้าวเจ้า", "rice flour"),
        ("แป้งมันสำปะหลัง", "tapioca starch"), ("แป้งข้าวโพด", "corn starch"),
        ("น้ำตาลทราย", "granulated sugar"), ("น้ำตาลไอซิ่ง", "icing sugar"),
        ("น้ำตาลทรายแดง", "brown sugar"), ("เนยจืด", "unsalted butter"),
        ("เนยเค็ม", "salted butter"), ("มาการีน", "margarine"), ("ไข่ไก่", "eggs"),
        ("ผงฟู", "baking powder"), ("เบกกิ้งโซดา", "baking soda"), ("ยีสต์", "instant yeast"),
        ("วิปปิ้งครีม", "whipping cream"), ("ครีมชีส", "cream cheese"),
        ("ช็อกโกแลตชิพ", "chocolate chips"), ("ดาร์กช็อกโกแลต", "dark chocolate couverture"),
        ("ไวท์ช็อกโกแลต", "white chocolate"), ("กลิ่นวานิลลา", "vanilla extract"),
        ("อัลมอนด์สไลซ์", "sliced almonds"), ("ผงอัลมอนด์", "almond flour"),
        ("สตรอว์เบอร์รี่สด", "fresh strawberries"), ("บลูเบอร์รี่", "blueberries"),
        ("แยมสตรอว์เบอร์รี่", "strawberry jam"), ("เจลาติน", "gelatin sheets"),
        ("ผงวุ้น", "agar powder"), ("ลูกเกด", "raisins"), ("มะพร้าวขูด", "shredded coconut"),
        ("กะทิกล่อง", "coconut milk for dessert"), ("ฟองดองท์", "fondant"),
        ("สีผสมอาหาร", "food coloring"), ("เกลือป่น", "table salt"),
        ("ผงมัทฉะทำขนม", "matcha for baking"), ("ผงโกโก้ทำขนม", "cocoa powder for baking"),
        ("บิสกิตไดเจสทีฟ", "digestive biscuits"), ("นมข้นจืด", "evaporated milk"),
        ("เผือกนึ่ง", "steamed taro"), ("ใบเตย", "pandan leaves"), ("มะม่วงสุก", "ripe mango"),
        ("ข้าวเหนียว", "glutinous rice"), ("ถั่วเขียวเราะเปลือก", "split mung beans"),
        ("คาราเมลซอสทำขนม", "caramel for cake"), ("น้ำมันพืช", "vegetable oil"),
        ("แป้งเค้กสำเร็จรูป", "cake mix"), ("แป้งพาย", "pastry flour"), ("แป้งทาร์ต", "tart shell"),
        ("แป้งโดนัท", "donut flour"), ("แป้งบัวลอย", "glutinous rice flour"), ("แป้งท้าวยายม่อม", "arrowroot flour"),
        ("ไข่เป็ด", "duck eggs"), ("ไข่แดง", "egg yolk"), ("เนยสด", "fresh butter"), ("เนยขาว", "shortening"),
        ("ซาวครีม", "sour cream"), ("มาสคาโปเน่", "mascarpone"), ("ครีมสด", "fresh cream"),
        ("ช็อกโกแลตคอมพาวด์", "compound chocolate"), ("เกล็ดช็อกโกแลต", "chocolate sprinkles"),
        ("น้ำตาลมะพร้าว", "coconut sugar"), ("น้ำตาลปี๊บ", "palm sugar block"), ("กลูโคสไซรัป", "glucose syrup"),
        ("ผงครีมทาร์ทาร์", "cream of tartar"), ("ผงเจลาตินแผ่น", "gelatin powder"), ("วอลนัท", "walnuts"),
        ("พีแคน", "pecans"), ("พิสตาชิโอ", "pistachio"), ("งาดำ", "black sesame"), ("ถั่วแดงกวน", "red bean paste"),
        ("ไส้คัสตาร์ด", "custard filling"), ("ผลไม้กระป๋อง", "canned fruit cocktail"), ("ลูกพีชกระป๋อง", "canned peach"),
        ("เชอร์รี่เชื่อม", "maraschino cherry"), ("ส้มเชื่อม", "candied orange peel"), ("กล้วยหอม", "banana"),
        ("ฟักทอง", "pumpkin"), ("มันม่วง", "purple sweet potato"), ("ชีสเชดด้า", "cheddar cheese"),
        ("โยเกิร์ตทำขนม", "plain yogurt for baking"), ("ซินนามอนป่น", "ground cinnamon"),
    ],
    "drink": [
        ("เมล็ดกาแฟคั่วกลาง", "medium roast coffee beans"), ("เมล็ดกาแฟคั่วเข้ม", "dark roast coffee beans"),
        ("กาแฟสำเร็จรูป", "instant coffee"), ("นมสด", "fresh milk"), ("นมจืดยูเอชที", "uht milk"),
        ("นมข้นหวาน", "sweetened condensed milk"), ("นมโอ๊ต", "oat milk"), ("นมอัลมอนด์", "almond milk"),
        ("ชาไทย", "thai tea leaves"), ("ชาเขียวมัทฉะ", "matcha green tea"), ("ชาดำ", "black tea"),
        ("ชาอู่หลง", "oolong tea"), ("ชาเอิร์ลเกรย์", "earl grey tea"), ("ผงโกโก้", "cocoa drink powder"),
        ("ไซรัปคาราเมล", "caramel syrup"), ("ไซรัปวานิลลา", "vanilla syrup"),
        ("ไซรัปเฮเซลนัท", "hazelnut syrup"), ("น้ำเชื่อม", "simple syrup"),
        ("น้ำผึ้ง", "honey"), ("ซอสช็อกโกแลต", "chocolate sauce"), ("น้ำแข็ง", "ice cubes"),
        ("น้ำดื่ม", "drinking water"), ("โซดา", "soda water"), ("มะนาว", "lime"),
        ("น้ำส้มคั้น", "orange juice"), ("ผงชานมไต้หวัน", "milk tea powder"),
        ("ไข่มุกบุก", "tapioca pearls"), ("วิปครีมกระป๋อง", "whipped cream spray"),
        ("ครีมเทียม", "non dairy creamer"), ("เพียวเร่สตรอว์เบอร์รี่", "strawberry puree"),
        ("ผงเผือกชง", "taro drink powder"), ("ชาอัญชัน", "butterfly pea tea"),
        ("น้ำตาลสด", "palm sugar syrup"), ("ใบสะระแหน่", "mint leaves"), ("น้ำมะพร้าว", "coconut water"),
        ("ชาพีช", "peach tea"), ("ผงปั่นเบสเฟรปเป้", "frappe base powder"),
        ("กาแฟดริปซอง", "drip coffee bag"), ("กาแฟสกัดเย็น", "cold brew concentrate"), ("แคปซูลกาแฟ", "coffee capsule"),
        ("นมพาสเจอร์ไรส์", "pasteurized milk"), ("นมถั่วเหลือง", "soy milk"), ("นมผงพร่องมันเนย", "skim milk powder"),
        ("ไซรัปสตรอว์เบอร์รี่", "strawberry syrup"), ("ไซรัปบลูเคอราซาว", "blue curacao syrup"), ("ไซรัปลิ้นจี่", "lychee syrup"),
        ("ไซรัปเสาวรส", "passion fruit syrup"), ("น้ำเชื่อมน้ำตาลทรายแดง", "brown sugar syrup"), ("ชามะลิ", "jasmine tea"),
        ("ชาคาโมมายล์", "chamomile tea"), ("ชาตะไคร้", "lemongrass tea"), ("ชาเขียวญี่ปุ่น", "sencha"),
        ("ใบชาเขียวไทย", "thai green tea leaves"), ("ผงโฮจิฉะ", "hojicha powder"), ("ผงชาไทยพร้อมชง", "thai tea mix"),
        ("น้ำมะพร้าวน้ำหอม", "fresh coconut"), ("เสาวรส", "passion fruit"), ("แตงโม", "watermelon"), ("ส้มเขียวหวาน", "tangerine"),
        ("วุ้นมะพร้าวใส่น้ำ", "nata de coco"), ("เยลลี่กาแฟ", "coffee jelly"), ("ป๊อปปิ้งโบบา", "popping boba"),
        ("โทนิค", "tonic water"), ("ยาคูลท์", "yakult"), ("น้ำผึ้งมะนาว", "honey lemon"), ("ผงมอลต์", "malt powder"),
        ("ไมโล", "milo"), ("โอวัลติน", "ovaltine"), ("วิปปิ้งครีมทำเครื่องดื่ม", "whipping cream for drinks"),
    ],
    "packaging": [
        ("แก้วกระดาษ", "paper cup"), ("แก้วพลาสติก", "plastic cup pet"), ("ฝาโดม", "dome lid"),
        ("ฝายกดื่ม", "sip lid"), ("หลอดกระดาษ", "paper straw"), ("หลอดไข่มุก", "boba straw"),
        ("กล่องเค้ก", "cake box"), ("กล่องเบเกอรี่ฝาใส", "clear bakery box"),
        ("ฐานรองเค้ก", "cake board"), ("ถุงกระดาษคราฟท์", "kraft paper bag"),
        ("ถุงหิ้วพลาสติก", "plastic carry bag"), ("ถุงใส่แก้ว", "cup carrier bag"),
        ("ปลอกแก้วกันร้อน", "cup sleeve"), ("ถาดหิ้วแก้ว", "cup holder tray"),
        ("ช้อนพลาสติก", "plastic spoon"), ("ส้อมไม้", "wooden fork"), ("ซองกระดาษใส่ขนม", "pastry paper bag"),
        ("สติกเกอร์โลโก้", "logo sticker"), ("กระดาษไขรองอบ", "parchment paper"),
        ("ถ้วยฟอยล์", "foil cup"), ("ถ้วยกระดาษคัพเค้ก", "cupcake liner"),
        ("ฟิล์มยืดห่ออาหาร", "cling film"), ("ริบบิ้นผูกกล่อง", "gift ribbon"),
        ("กล่องพลาสติกใส", "plastic container"), ("ขวดพลาสติกใส่น้ำ", "pet bottle"),
        ("ซีลปิดแก้ว", "cup sealing film"), ("กระดาษห่อแซนด์วิช", "sandwich wrap paper"),
        ("ถุงซิปล็อค", "zip lock bag"), ("ทิชชูห่อขนม", "food tissue wrap"),
        ("กล่องกระดาษใส่โดนัท", "donut box"),
        ("แก้วกาแฟร้อน", "hot coffee cup"), ("แก้วพลาสติกพีพี", "pp cup"), ("แก้วทรงยู", "u shape cup"),
        ("ฝาเรียบ", "flat lid"), ("ฝาปิดแก้วกาแฟร้อน", "hot cup lid"), ("หลอดงอ", "bendy straw"), ("หลอดห่อฟิล์ม", "wrapped straw"),
        ("กล่องสแน็คบ็อกซ์", "snack box"), ("กล่องเค้กชิ้น", "cake slice box"), ("กล่องคุกกี้", "cookie box"),
        ("ขวดแก้วใส่เครื่องดื่ม", "glass bottle"), ("ฝาขวดพลาสติก", "bottle cap"), ("ถุงหิ้วแก้วเดี่ยว", "single cup bag"),
        ("ถุงคราฟท์มีหูหิ้ว", "kraft handle bag"), ("ถุงใส", "clear plastic bag"), ("ถุงร้อน", "hot food bag"),
        ("ถาดกระดาษ", "paper tray"), ("กระดาษรองแก้ว", "paper coaster"), ("ไม้คนกาแฟ", "coffee stirrer"),
        ("ไม้จิ้มขนม", "toothpick"), ("ช้อนไอศกรีม", "ice cream spoon"), ("ถ้วยไอศกรีม", "ice cream cup"),
        ("กล่องข้าวกระดาษ", "paper food box"), ("ซองใส่ช้อน", "cutlery pouch"), ("ป้ายแท็กกล่องเค้ก", "cake tag"),
        ("ฟิล์มหดห่อกล่อง", "shrink film"), ("ยางรัดถุง", "rubber band"), ("โดมพลาสติกครอบเค้ก", "cake dome"),
    ],
    "cleaning": [
        ("น้ำยาล้างจาน", "dishwashing liquid"), ("น้ำยาถูพื้น", "floor cleaner"),
        ("น้ำยาเช็ดกระจก", "glass cleaner"), ("น้ำยาฆ่าเชื้อ", "disinfectant"),
        ("แอลกอฮอล์สเปรย์", "alcohol spray"), ("ฟองน้ำล้างจาน", "dish sponge"),
        ("ฝอยขัดหม้อ", "steel scrubber"), ("ผ้าไมโครไฟเบอร์", "microfiber cloth"),
        ("ไม้ถูพื้น", "floor mop"), ("ไม้กวาด", "broom"), ("ที่ตักผง", "dustpan"),
        ("ถุงขยะดำ", "garbage bag"), ("ถังขยะ", "trash bin"), ("ถุงมือยาง", "rubber gloves"),
        ("ถุงมือไนไตรล์", "nitrile gloves"), ("สบู่ล้างมือ", "hand soap"),
        ("เจลแอลกอฮอล์", "hand sanitizer gel"), ("ผงซักฟอก", "laundry detergent"),
        ("น้ำยาล้างเครื่องชงกาแฟ", "espresso machine cleaner"), ("ผงล้างหัวชง", "coffee machine descaler"),
        ("แปรงล้างแก้ว", "cup brush"), ("น้ำยาขจัดคราบไขมัน", "degreaser"),
        ("กระดาษทิชชูม้วน", "toilet tissue roll"), ("กระดาษเช็ดมือ", "paper towel"),
        ("น้ำยาล้างห้องน้ำ", "toilet cleaner"), ("สเปรย์กำจัดแมลง", "insect spray"),
        ("ผ้าขี้ริ้ว", "cleaning rag"), ("หมวกคลุมผม", "hair net"),
        ("น้ำยาปรับผ้านุ่ม", "fabric softener"), ("ผ้าเช็ดโต๊ะ", "table wiping cloth"),
        ("น้ำยาล้างจานถุงเติม", "dish soap refill"), ("น้ำยาทำความสะอาดอเนกประสงค์", "all purpose cleaner"),
        ("น้ำยาขัดสแตนเลส", "stainless cleaner"), ("ผงขัดอเนกประสงค์", "scouring powder"), ("น้ำส้มสายชูทำความสะอาด", "cleaning vinegar"),
        ("คลอรีน", "chlorine bleach"), ("น้ำยาซักผ้าขาว", "bleach"), ("ฟองน้ำตาข่าย", "mesh sponge"),
        ("แปรงขัดพื้น", "floor brush"), ("ไม้ม็อบดันฝุ่น", "dust mop"), ("ไม้รีดน้ำ", "squeegee"),
        ("ถังน้ำพร้อมที่บีบ", "mop bucket"), ("ถุงขยะสีเขียว", "green garbage bag"), ("ถุงมือพลาสติกใส", "disposable plastic gloves"),
        ("ผ้าปิดจมูก", "face mask"), ("กระดาษเช็ดมือแบบแผ่น", "hand towel paper"), ("ทิชชูเปียก", "wet wipes"),
        ("สเปรย์ปรับอากาศ", "air freshener"), ("ลูกเหม็น", "mothballs"), ("น้ำยาล้างคราบตะกรัน", "limescale remover"),
        ("เม็ดทำความสะอาดเครื่องชง", "cleaning tablets espresso"), ("แปรงล้างหัวชงกาแฟ", "group head brush"),
        ("ผ้าทำความสะอาดก้านสตีม", "steam wand cloth"), ("น้ำยาล้างพื้นครัว", "kitchen floor cleaner"),
        ("เจลล้างมือ", "hand wash gel"), ("ไม้ปัดฝุ่น", "feather duster"),
    ],
    "other": [
        ("ค่าแก๊สหุงต้ม", "lpg gas refill"), ("ค่าไฟฟ้า", "electricity bill"), ("ค่าน้ำประปา", "water bill"),
        ("ค่าอินเทอร์เน็ต", "internet bill"), ("ค่าเช่าร้าน", "shop rent"), ("ค่าขนส่ง", "delivery fee"),
        ("ค่าซ่อมเครื่องชง", "machine repair"), ("หลอดไฟ", "light bulb"), ("ถ่านไฟฉาย", "aa battery"),
        ("ปากกา", "ballpoint pen"), ("กระดาษความร้อน", "thermal receipt paper"),
        ("เทปกาว", "adhesive tape"), ("กรรไกร", "scissors"), ("ปลั๊กพ่วง", "power strip"),
        ("ต้นไม้ประดับร้าน", "decorative plant"), ("ป้ายเมนู", "menu board"),
        ("ค่าโฆษณาออนไลน์", "online ads"), ("ค่าธรรมเนียมแอปเดลิเวอรี่", "delivery app commission"),
        ("แก้วเซรามิก", "ceramic mug"), ("ถาดเสิร์ฟ", "serving tray"), ("เครื่องชั่งดิจิทัล", "digital scale"),
        ("พิมพ์อบเค้ก", "cake pan"), ("ตะกร้อมือ", "hand whisk"), ("ถ้วยตวง", "measuring cup"),
        ("ผ้ากันเปื้อน", "apron"), ("เหยือกตีฟองนม", "milk pitcher"), ("ที่กดแทมเปอร์", "coffee tamper"),
        ("ค่าบริการบัญชี", "accounting service"), ("เก้าอี้", "chair"), ("สายไฟ", "electrical wire"),
        ("ค่าที่จอดรถ", "parking fee"), ("ค่าโทรศัพท์", "mobile phone bill"),
        ("ค่าจ้างพนักงานพาร์ทไทม์", "part time wage"), ("ค่าประกันร้าน", "shop insurance"), ("ค่าซ่อมแอร์", "air conditioner repair"),
        ("ค่าล้างแอร์", "air conditioner cleaning"), ("ค่ากำจัดปลวก", "pest control service"), ("ค่าพิมพ์ใบปลิว", "flyer printing"),
        ("ค่าออกแบบโลโก้", "logo design fee"), ("ค่าธรรมเนียมธนาคาร", "bank fee"), ("ค่าธรรมเนียมบัตรเครดิต", "card fee"),
        ("ค่าโปรแกรมขายหน้าร้าน", "pos subscription"), ("ค่าเพลงในร้าน", "music streaming"), ("โคมไฟ", "lamp"),
        ("พัดลม", "electric fan"), ("ปลั๊กไฟ", "power plug"), ("กาวร้อน", "super glue"), ("แฟ้มเอกสาร", "file folder"),
        ("สมุดบัญชี", "account book"), ("กระดาษเอสี่", "a4 paper"), ("หมึกพิมพ์", "printer ink"), ("มีดทำครัว", "kitchen knife"),
        ("เขียงพลาสติก", "cutting board"), ("ไม้พายซิลิโคน", "silicone spatula"), ("หัวบีบครีม", "piping tip"),
        ("ถุงบีบครีม", "piping bag reusable"), ("เครื่องปั่น", "blender"), ("ที่ตีไข่ไฟฟ้า", "electric mixer"),
        ("ค่าส่งพัสดุ", "parcel shipping"), ("ค่าน้ำมันรถ", "fuel"), ("ค่าวินมอเตอร์ไซค์", "motorbike taxi"),
    ],
}

# ยี่ห้อ/ขนาดผูกกับหมวด (สะท้อนใบเสร็จจริง) + ชุดกลางที่ใช้ได้ทุกหมวด (ร้านค้าส่ง)
COMMON_BRANDS = ["makro", "lotus", "big c", "tops", "เอโร่", "แม็คโคร", "โลตัส", "ท็อปส์"]
BRANDS = {
    "baking": ["ตราบัวแดง", "ตรามิตรผล", "ยูเอฟเอ็ม", "อิมพีเรียล", "ตราห่าน", "ufm", "imperial",
               "anchor", "president", "elle&vire", "callebaut", "orchid", "ตราว่าว", "ซีพี", "cp"],
    "drink": ["monin", "torani", "nestle", "เนสท์เล่", "เมจิ", "โฟร์โมสต์", "ดัชมิลล์", "meiji", "foremost",
              "ตรามือ", "chatramue", "ranong tea", "lin", "หนองโพ", "oatside", "dao coffee", "ดอยช้าง"],
    "packaging": ["ecoware", "gracz", "เกรซ", "fest", "เฟสท์", "ตราช้าง", "sealpack", "แพคเกจดี", "srithai",
                  "ศรีไทย", "smart pack"],
    "cleaning": ["ซันไลต์", "มาจิคลีน", "ไลปอนเอฟ", "sunlight", "magiclean", "3m", "scotch-brite", "สก๊อตช์-ไบรต์",
                 "เดทตอล", "dettol", "โพลี-ไบรท์", "poly-brite", "เป็ด", "บรีส", "breeze", "คิงส์สเตลล่า"],
    "other": ["ปตท.", "ptt", "การไฟฟ้า", "ais", "true", "ทรู", "grab", "lineman", "panasonic", "ikea",
              "อิเกีย", "โฮมโปร", "homepro", "pantip", "ofm", "office mate"],
}
SIZES = {
    "baking": ["1 กก.", "500 ก.", "1kg", "500g", "250g", "6 ฟอง", "30 ฟอง", "แผง", "ถุง", "ลัง", "200 มล.", "1 ลิตร", "ก้อน"],
    "drink": ["1L", "2 ลิตร", "946 มล.", "750ml", "500g", "250g", "1 กก.", "ขวด", "แกลลอน", "ถุง", "ลัง", "กระป๋อง", "แพ็ค 12"],
    "packaging": ["12 ออนซ์", "16oz", "22oz", "แพ็ค 50", "50 ใบ", "100 ชิ้น", "1000 ใบ", "#5", "#7", "ม้วน", "แพ็ค", "8 นิ้ว", "ลัง"],
    "cleaning": ["3.8 ลิตร", "500 มล.", "แกลลอน", "ขวด", "ถุงเติม", "แพ็ค 6", "ม้วน", "size m", "size l", "ชิ้น", "แพ็ค 3"],
    "other": ["", "เดือน 11", "ครั้ง", "ชิ้น", "ตัว", "งวด", "ถัง 15 กก.", "x2", "ชุด", "รอบบิล"],
}
PREFIX = ["", "", "", "*", "1x ", "2 x ", "3 ", "ซื้อ ", "", "#", "สินค้า "]
THAI_CONFUSE = {"ข": "ฃ", "ด": "ต", "บ": "ป", "ผ": "ฝ", "ส": "ล", "ร": "ธ", "อ": "ย", "ห": "ท", "ม": "น"}


def ocr_noise(s: str, rnd: random.Random, rate: float = 0.06) -> str:
    """จำลองความผิดพลาดของ OCR: ตัวอักษรหาย/สลับ/คล้ายกัน"""
    out = []
    for ch in s:
        r = rnd.random()
        if r < rate / 3:
            continue
        if r < rate * 2 / 3 and ch in THAI_CONFUSE:
            out.append(THAI_CONFUSE[ch])
        elif r < rate and ch.isalpha() and ch.isascii():
            out.append(rnd.choice("abcdefghijklmnopqrstuvwxyz"))
        else:
            out.append(ch)
    return "".join(out) or s


def variants(key: str, th: str, en: str, rnd: random.Random, n: int) -> set[str]:
    seen: set[str] = set()
    tries = 0
    while len(seen) < n and tries < n * 20:
        tries += 1
        base = th if rnd.random() < 0.62 else en
        if rnd.random() < 0.3:
            base = f"{base} {en}" if base == th else f"{th} {en}" if rnd.random() < 0.3 else base
        if rnd.random() < 0.45:
            brand = rnd.choice(COMMON_BRANDS) if rnd.random() < 0.3 else rnd.choice(BRANDS[key])
            base = f"{brand} {base}" if rnd.random() < 0.5 else f"{base} {brand}"
        if rnd.random() < 0.6:
            base = f"{base} {rnd.choice(SIZES[key])}".strip()
        if base.isascii() and rnd.random() < 0.5:
            base = base.upper() if rnd.random() < 0.5 else base.title()
        base = rnd.choice(PREFIX) + base
        if rnd.random() < 0.25:
            base = ocr_noise(base, rnd)
        seen.add(base.strip())
    return seen


def build(per_item: int, seed: int) -> list[dict]:
    rnd = random.Random(seed)
    rows = []
    for key, items in BASE_ITEMS.items():
        for th, en in items:
            group = f"{key}:{en}"
            for name in [th, en, *variants(key, th, en, rnd, per_item)]:
                rows.append({"name": name, "category": KEY_TO_NAME[key], "group": group, "source": "seed"})
    extra = DATA_DIR / "extra_labeled.csv"
    if extra.exists():
        with extra.open(encoding="utf-8-sig") as f:
            for i, r in enumerate(csv.DictReader(f)):
                if r.get("name") and r.get("category") in CATEGORY_NAMES:
                    rows.append({"name": r["name"].strip(), "category": r["category"],
                                 "group": r.get("group") or f"extra:{i}", "source": "extra"})
    # ลบรายการซ้ำ (ชื่อเดียวกันต่างหมวดจะเก็บไว้ตัวแรก)
    uniq, out = set(), []
    for r in rows:
        k = r["name"].lower()
        if k not in uniq:
            uniq.add(k)
            out.append(r)
    rnd.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-item", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rows = build(args.per_item, args.seed)
    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / "expense_items.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name", "category", "group", "source"])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"saved {len(rows)} rows -> {out}")
    for k, v in Counter(r["category"] for r in rows).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
