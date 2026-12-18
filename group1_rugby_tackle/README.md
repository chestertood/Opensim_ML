# กลุ่ม 1: Rugby tackle

## ติดตั้ง (ครั้งแรกครั้งเดียว)
1. ติดตั้ง Python 3.12 จาก python.org (ติ๊ก "Add python.exe to PATH")
2. เปิดโฟลเดอร์นี้ใน VS Code แล้วเปิด Terminal (Ctrl + `) พิมพ์ทีละบรรทัด:
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. ใน VS Code: Ctrl+Shift+P → "Python: Select Interpreter" → เลือก `.venv`
4. ถ้าจะใช้ `arm_hit_v2.py` ต้องติดตั้ง **OpenSim 4.6 GUI** ด้วย (โมเดล Arm26 มากับ GUI) ไฟล์อื่นไม่ต้องใช้ GUI

> ⚠️ อย่าย้ายโฟลเดอร์นี้ไปไว้ใน path ที่มีภาษาไทย OpenSim อาจเปิดไฟล์ไม่ได้

## ไฟล์ (แก้กล่อง "ปรับตรงนี้" ที่หัวไฟล์ แล้วกด Run ▷)
| ไฟล์ | ทำอะไร | ผลออกที่ |
|---|---|---|
| `tackle_2person/tackle_dataset.py` | ★ สร้าง dataset การชน 2 คน | `tackle_2person/outputs/tackle_dataset_<เลข>.csv` |
| `tackle_2person/example_ml.py` | ML (Random Forest) บน dataset | พิมพ์ R², รูป `outputs/example_ml.png` |
| `tackle_2person/tackle_2person.py` | การชน 1 ครั้ง (ไม่ต้องรันเอง) | `outputs/tackle.osim`, `tackle_states.sto` |
| `tackle_2person/animate_tackle.py` | GIF ดูการชน (รัน `tackle_2person.py` ก่อน) | `outputs/tackle.gif` |
| `arm_hit/arm_hit_v2.py` | dataset แขนโดนชน (Arm26) | `arm_hit/arm_hit_v2_<เลข>.csv` |
| `arm_hit/train_model2.py` | ML ทำนาย strain/แรงที่เพิ่มขึ้น | `model2_results.csv`, `fig_importance.png` |

**dataset ชุดหลักมีให้แล้ว:** `tackle_2person/outputs/tackle_dataset.csv` (2000 การชน) และ `arm_hit/arm_hit_v2_results.csv` (2000 cases)

## ⚠️ ข้อควรระวัง
- ใช้ได้: `head_g`, `hic15`, `trunk_g`
- **ยังห้ามเขียนผล:** `ankle_xBW`, `knee_xBW`, `hip_xBW` เพราะมีแรงกระชากจาก sim ปน (รอแก้ใน sim)
- ห้ามแก้ `BODY_K`, `BODY_C`, `JOINT_KC` ใน `tackle_2person.py`

## ใช้ AI ช่วย
ก๊อป `AI_CONTEXT.md` ทั้งไฟล์ไปวางในแชต AI เป็นข้อความแรก แล้วค่อยถาม
