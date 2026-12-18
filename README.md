# Opensim_ML

จำลองด้วย OpenSim → ได้ dataset → เทรน ML ทำนายค่าแทน (proxy) ของการบาดเจ็บ เช่น ความเร่งศีรษะ (g), HIC15, แรงข้อต่อ, strain กล้ามเนื้อ
**ผลที่ได้คือ "ภาระ/ความเสี่ยงตามเกณฑ์" ไม่ใช่การบาดเจ็บจริง** และ ML เรียนรู้ตัว simulator ไม่ใช่โลกจริง

| โฟลเดอร์ | งาน | เริ่มที่ไฟล์ |
|---|---|---|
| `group1_rugby_tackle/` | **กลุ่ม 1:** แรงที่กระทำต่อคนตอนชนในรักบี้ (คน 2 คนชนกัน + แขน Arm26 โดนชน) | `tackle_2person/tackle_dataset.py` |
| `group2_landing_muscle/` | **กลุ่ม 2:** แรงกล้ามเนื้อขาตอนกระโดดลง (mocap จริง → IK → กล้ามเนื้อ) | `landing_dataset.py` |

แต่ละกลุ่มมี `README.md` (วิธีใช้), `requirements.txt` และ `AI_CONTEXT.md` (ไว้วางในแชต AI) ของตัวเอง

## ติดตั้ง (ครั้งแรก)
ต้องใช้ Python 3.11–3.13 (ทดสอบแล้วบน 3.12, Windows) เปิดโฟลเดอร์ของกลุ่มตัวเองใน VS Code แล้วพิมพ์ใน Terminal:
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -c "import opensim; print(opensim.__version__)"
```
ถ้าบรรทัดสุดท้ายพิมพ์ `4.6` ได้ แปลว่าพร้อมใช้
ถ้าจะใช้ `arm_hit_v2.py` ต้องลง [OpenSim 4.6 GUI](https://simtk.org/projects/opensim) ด้วย เพราะโมเดล Arm26 มากับตัว GUI

> ⚠️ อย่าวางโฟลเดอร์ไว้ใน path ที่มีภาษาไทย เพราะ OpenSim อาจเปิดไฟล์ไม่ได้

## ใช้งาน
แก้ค่าในกล่อง "ปรับตรงนี้" ที่หัวไฟล์ แล้วกด Run ▷ (หรือใช้คำสั่ง `python <ไฟล์>.py`) ผลจะออกที่โฟลเดอร์ `outputs/`

```
# กลุ่ม 1
python tackle_2person/tackle_dataset.py   # สุ่มการชน N ครั้ง -> outputs/tackle_dataset_<เลข>.csv (2000 ครั้ง ~24 นาที บน 6 core)
python tackle_2person/example_ml.py       # Random Forest บน dataset -> R², รูป
python arm_hit/train_model2.py            # ML บน arm_hit_v2_results.csv

# กลุ่ม 2 (ต้องต่อเน็ต: ดึง c3d จาก Figshare อัตโนมัติ)
python landing_dataset.py                 # scale + IK ทุก trial -> outputs/landing_dataset_<เลข>.csv (~4-5 นาที/คน)
```

dataset ที่มีให้ใช้เลย: `group1_rugby_tackle/tackle_2person/outputs/tackle_dataset.csv` (2000 การชน) และ `group1_rugby_tackle/arm_hit/arm_hit_v2_results.csv`

## ⚠️ ข้อจำกัด (อ่านก่อนเขียนผล)
- กลุ่ม 1: ห้ามแก้ `BODY_K`, `BODY_C`, `JOINT_KC` ใน `tackle_2person.py` เพราะยังไม่ได้ calibrate ใช้เทียบเชิงสัมพัทธ์ได้ แต่อ้างเป็น kN จริงไม่ได้ ยังห้ามเขียนผล `ankle/knee/hip_xBW`
- กลุ่ม 2: ยังห้ามใช้ตัวเลขจาก `muscle_forces.py` เพราะ residual ยังไม่ผ่านเกณฑ์ ห้ามรวม csv ที่ใช้ `MARKER_WEIGHT` ต่างกัน และให้กรอง trial ด้วยคอลัมน์ `ik_ok` แทนการลบทิ้ง

## ที่มาของข้อมูล
- `group2_landing_muscle/data_acl_landing/`: ACL jump-landing dataset, Sci Data 2025, Figshare [10.6084/m9.figshare.28890545](https://doi.org/10.6084/m9.figshare.28890545.v1), CC BY 4.0 (ใน repo มีแค่ sub01, `fetch_dj.py` ใช้ดึงคนอื่นเพิ่ม)
- `group1_rugby_tackle/body_composition/nhanes_adults.csv`: CDC NHANES (public domain)

## License
Code: MIT (see `LICENSE`). Third-party data keeps its own license:
- group2_landing_muscle/data_acl_landing/: ACL jump-landing dataset, Calisti, Mohr,
  Federolf (2025), Scientific Data, doi:10.6084/m9.figshare.28890545, CC BY 4.0.
- group1_rugby_tackle/body_composition/nhanes_adults.csv: CDC NHANES, public domain.
