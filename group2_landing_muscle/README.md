# กลุ่ม 2: Landing muscle

## ติดตั้ง (ครั้งแรกครั้งเดียว)
1. ติดตั้ง Python 3.12 จาก python.org (ติ๊ก "Add python.exe to PATH")
2. เปิดโฟลเดอร์นี้ใน VS Code แล้วเปิด Terminal (Ctrl + `) พิมพ์ทีละบรรทัด:
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. ใน VS Code: Ctrl+Shift+P → "Python: Select Interpreter" → เลือก `.venv`
4. ต้องต่ออินเทอร์เน็ต ข้อมูล c3d ของแต่ละคนจะถูกดึงจาก Figshare อัตโนมัติตอนรัน

> ⚠️ อย่าย้ายโฟลเดอร์นี้ไปไว้ใน path ที่มีภาษาไทย OpenSim อาจเปิดไฟล์ไม่ได้

## ไฟล์
| ไฟล์ | ทำอะไร |
|---|---|
| `landing_dataset.py` | ★ สร้าง dataset: แก้กล่อง "ปรับตรงนี้" (`SUBJECTS`, `TASK`, `IK_ERR_OK`, `MARKER_WEIGHT`) แล้วกด Run ▷ |
| `landing_ik.py` | scale + IK ทีละ trial (`landing_dataset.py` เรียกให้เอง) |
| `fetch_dj.py` | ดึงข้อมูลจาก Figshare (`landing_dataset.py` เรียกให้เอง) |
| `muscle_forces.py` | แรงกล้ามเนื้อ: **ยังห้ามใช้ตัวเลข** (residual ไม่ผ่านเกณฑ์) |
| `animate_landing.py` | ฟังก์ชันช่วยอ่านไฟล์ (ไม่ต้องรันเอง) |
| `data_acl_landing/` | โมเดล, ไฟล์ setup, `participant_log.xlsx` (**ห้ามแก้**) |

## ผลที่ได้ (โฟลเดอร์ `outputs/`)
- `landing_dataset_<เลข>.csv`: 1 แถว = 1 trial
- `landing_dataset_<เลข>_settings.txt`: ค่าที่ใช้รอบนั้น
- ใช้เวลาประมาณ 4–5 นาทีต่อคน แบ่งคนกันรันคนละเครื่อง แล้วค่อยรวม csv

## ⚠️ ข้อควรระวัง
- csv ที่ใช้ `MARKER_WEIGHT` ต่างกัน ห้ามรวมกัน
- trial ที่ `ik_ok = False` ห้ามลบ ให้ใช้คอลัมน์นี้กรองออกแทน และต้องรายงานว่าตัดไปกี่ trial

## ใช้ AI ช่วย
ก๊อป `AI_CONTEXT.md` ทั้งไฟล์ไปวางในแชต AI เป็นข้อความแรก แล้วค่อยถาม
