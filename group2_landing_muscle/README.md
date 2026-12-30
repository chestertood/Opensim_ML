# กลุ่ม 2: Landing muscle

ใช้ข้อมูลเปิด *ACL jump-landing dataset* (Calisti, Mohr, Federolf 2025, Sci Data, CC BY 4.0,
doi:10.6084/m9.figshare.28890545) 43 คน (ACL 21 / control 22) กระโดดลงก่อนและหลังเมื่อยล้า

**งานวิจัย (ML/DL):** ใช้ OpenSim คำนวณแรงกล้ามเนื้อขณะลงพื้นเป็น "คำตอบ" แล้วสอน deep learning
ให้ทำนายแรงกล้ามเนื้อจากมุมข้อต่ออย่างเดียว (ไม่ต้องใช้ OpenSim / force plate) และตรวจว่าโมเดล
ยังเห็นความต่าง ACL × fatigue เหมือน OpenSim ไหม

![drop jump sub01: โมเดล OpenSim ขยับตาม IK (ซ้าย) กับแรงพื้นแนวดิ่ง (ขวา)](docs/drop_jump_s01.gif)

*sub01 drop jump: ก้าวลงจากกล่อง → ลงพื้น (แรง ~4 เท่าน้ำหนักตัว, เข่างอลึก) → กระโดดขึ้น → ลงอีกครั้ง
โมเดลขยับตามมุมจาก IK · เส้นแดง = ขาขวา · สร้างด้วย* `python animate_landing.py s01_DJ_t1 sub01 1.7 3.4`

---

## ติดตั้ง (ครั้งแรกครั้งเดียว)
1. ติดตั้ง Python 3.12 จาก python.org (ติ๊ก "Add python.exe to PATH")
2. เปิดโฟลเดอร์นี้ใน VS Code แล้วเปิด Terminal (Ctrl + `) พิมพ์ทีละบรรทัด:
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   งาน ML/DL ต้องมีเพิ่ม: `pip install torch xgboost scikit-learn statsmodels spm1d`
3. ใน VS Code: Ctrl+Shift+P → "Python: Select Interpreter" → เลือก `.venv`
4. ต้องต่ออินเทอร์เน็ต ข้อมูล c3d ของแต่ละคนจะถูกดึงจาก Figshare อัตโนมัติตอนรัน

> ⚠️ อย่าย้ายโฟลเดอร์นี้ไปไว้ใน path ที่มีภาษาไทย OpenSim อาจเปิดไฟล์ไม่ได้
> ⚠️ `outputs/` ใหญ่ ~8 MB ต่อ trial ถ้าโฟลเดอร์อยู่ใน OneDrive จะ sync ขึ้น cloud ทั้งหมด

---

## ภาพรวม flow

```
 Figshare (c3d: marker + force plate)
        │  fetch_dj.py
        ▼
 ① scale โมเดลตามร่างกาย (มวลจาก force plate)      landing_ik.py
        ▼
 ② IK  marker → มุมข้อต่อ                            landing_ik.py
        ▼
 ③ GRF แยกแรงพื้นเข้าเท้าซ้าย/ขวา                    muscle_forces.py (GRF_ONLY)
        ▼
 ④ RRA ปรับมุมเล็กน้อยให้สอดคล้องกับแรงพื้น          rra.py
        ▼
 ⑤ SO  แตกโมเมนต์ข้อต่อเป็นแรงกล้ามเนื้อ 80 มัด       muscle_forces.py
        ▼
 ⑥ QC  residual / reserve / saturation              so_qc.py
        ▼
 ⑦ แรง, strain, negative work ช่วงซับแรง             muscle_strain.py
        │
        │  (②-⑦ ทำทุก trial อัตโนมัติด้วย batch.py)
        ▼
 ⑧ รวมผล + ธง QC                                     batch.py collect
        ▼
 ⑨ dataset X (มุม) / Y (แรงกล้ามเนื้อ)                 build_dl_dataset.py
        ▼
 ⑩ เทรน + ทดสอบแบบแยกคน                             train_baselines.py, train_dl.py
```

**ช่วงเวลาที่วิเคราะห์:** 50 ms ก่อนเท้าแตะพื้น → มุมเข่างอสูงสุด (ช่วงซับแรง) ของขาแต่ละข้าง
ไม่ใช้ช่วงถีบตัวขึ้น เพราะ SO ถือว่าเอ็นแข็ง ทำให้ soleus เหลือแรง 0 ผิดจริงตอนหดตัวเร็ว

---

## วิธีรัน (งานวิจัย)

| ขั้น | คำสั่ง | ทำอะไร | เวลา |
|---|---|---|---|
| 1 | `python batch.py sub01 sub02 ...` | ดึงข้อมูล → scale → IK → GRF → RRA → SO → QC → strain ทุก trial DJ ของคนที่ระบุ | ~3 นาที/trial* |
| 1' | `python batch.py` | เหมือนข้างบน ทุกคน (43 คน, 258 trial) รันต่อจากที่ค้างได้ | ~2 ชม.* (7 trial พร้อมกัน) |
| 2 | `python batch.py collect` | รวมผลทุก trial → `stage1_muscles.csv`, `stage1_qc.csv` | วินาที |
| 3 | `python build_dl_dataset.py` | สร้าง dataset สำหรับ ML/DL | ~1-2 นาที* |
| 4 | `python train_baselines.py angles` | baseline: mean curve, Ridge, XGBoost | ~5-10 นาที* |
| 5 | `python train_dl.py cnn angles` | 1D-CNN (หรือ `gru`, หรือ `all all` = ทุกโมเดล × ทุกชุด feature) | ~5-15 นาที/โมเดล* (CPU) |
| (6) | `python stage1_stats.py` | สถิติ LMM + SPM1d ของ OpenSim (ใช้กับข้อ E5) | ~1 นาที |

\* ประมาณการ ยังไม่ได้วัดจริงหลังปรับปรุงล่าสุด

**เวลาต่อ trial (วัดจริงจาก sub01 ก่อนปรับ → หลังปรับ ประมาณ)**

| ขั้น | ก่อนปรับ (วัดจริง) | หลังปรับ (ประมาณ) | ปรับอะไร |
|---|---|---|---|
| IK | 2.3 นาที | ~0.4 นาที | ทำแค่ช่วงลงพื้น (`crop=True`) ไม่ใช่ทั้ง ~6 วินาที |
| GRF | 20 วินาที | 20 วินาที | |
| RRA | 1 นาที | ~0.7 นาที | หยุดหลังช่วงซับแรง 150 ms |
| SO | 2.5 นาที | ~1.3 นาที | หยุดที่มุมเข่างอสูงสุด |
| QC + strain | 20 วินาที | 20 วินาที | |
| **รวม** | **~6.5 นาที** | **~3 นาที** | |

รันทีละคน: `python batch.py sub01` · รันต่อหลังหยุดกลางคัน: สั่งคำสั่งเดิม (trial ที่เสร็จแล้วถูกข้าม)
log ต่อ trial: `outputs/logs/<trial>.log` · trial ที่ error จะถูกข้าม batch ทำต่อ

---

## พารามิเตอร์ที่ปรับได้

**ขั้น OpenSim (เปลี่ยนแล้วต้องรัน batch ใหม่)**

| ไฟล์ | พารามิเตอร์ | ค่าปัจจุบัน | ความหมาย |
|---|---|---|---|
| `batch.py` | `TASKS` | `("DJ",)` | ท่าที่รัน; เพิ่ม `"SLH"` (กระโดดขาเดียว) ได้ |
| `batch.py` | env `WORKERS` | 7 | จำนวน trial ที่รันพร้อมกัน (≤ จำนวน core − 1) |
| `muscle_forces.py` | env `FMAX_SCALE` | 2.0 | คูณแรงสูงสุดของกล้ามเนื้อทุกมัด (×1 กล้ามเนื้อเต็มกำลังจนไม่พอ) ใช้ 1.5 / 3 ทำ sensitivity |
| `muscle_forces.py` | `STRENGTH` | ทุกมัด 1.0 | คูณแรงเฉพาะกลุ่ม (vas, recfem, bf, semi, gas, soleus) จำลองอ่อนแรง / เมื่อยล้า |
| `muscle_forces.py` | `MASS_KG`, `HEIGHT_CM`, `LEG_RATIO` | None (คนจริง) | จำลองร่างกายอื่น (what-if) ผลแยกโฟลเดอร์ |
| `muscle_forces.py` | `LOWPASS` | 15 Hz | filter มุมและแรงพื้น (เท่ากับ paper ต้นฉบับ) |
| `muscle_forces.py` | `RRA_HZ` | 1000 | ความถี่ที่ SO คำนวณ (250 Hz พลาดช่วงกระแทก) |
| `muscle_forces.py` | `FZ_MIN`, `COP_MIN` | 20 N, 50 N | เกณฑ์ว่าเท้าแตะแผ่นวัดแรง / COP เชื่อถือได้ |
| `rra.py` | `TRACK_W`, kp/kv | ankle 50, knee/hip 5, อื่น 2; 400/40 | RRA ตามมุม IK แน่นแค่ไหน |
| `rra.py` | `LEAD`, `TAIL` | 0.15 s, 0.15 s | ช่วง RRA ก่อนแตะพื้น / หลังซับแรง |
| `animate_landing.py` | `ABSORB_MAX` | 0.25 s | เพดานความยาวช่วงซับแรงหลังแตะพื้น |
| `landing_ik.py` | `CROP_PRE`, `CROP_POST` | 0.4 s, 0.3 s | ช่วง IK รอบการลงพื้น |
| `so_qc.py` | `GUIDE_MOMENT` | 50 N·m | เกณฑ์ residual moment ของ `usable` (เข้ม = Hicks 2015 → `usable_strict`) |

**ขั้น ML/DL (เปลี่ยนแล้วรันแค่ข้อ 3-5)**

| ไฟล์ | พารามิเตอร์ | ค่าปัจจุบัน | ความหมาย |
|---|---|---|---|
| `build_dl_dataset.py` | `N_T` | 64 | จุดเวลาต่อ sample |
| `build_dl_dataset.py` | `MUSCLES` | 8 มัด | target (มีทั้งหมด 40 มัด/ขา) |
| `build_dl_dataset.py` | `ANGLES` | 13 มุม | feature มุมข้อต่อ |
| `train_*.py` | argument features | `angles` | `angles` (E1) · `angles+grf` (E2) · `all` = + มวล ส่วนสูง ขา เพศ (E3) |
| `train_baselines.py` | `FOLDS`, `SEED` | 5, 0 | จำนวน fold (แยกตามคน), seed |
| `train_dl.py` | `EPOCHS`, `PATIENCE`, `BATCH`, `LR` | 300, 30, 32, 1e-3 | การเทรน (หยุดเมื่อ validation ไม่ดีขึ้น 30 epoch) |
| `stage1_stats.py` | env `STRICT` | ปิด | `STRICT=1` ใช้แค่ trial ที่ผ่าน Hicks ทุกข้อ |

---

## Dataset สำหรับ ML/DL

1 sample = ขา 1 ข้างใน 1 การลงพื้น · DJ: 43 คน × 6 ครั้ง × 2 ขา = 516 samples ตามแผน · **ได้จริง 486 จาก 41 คน ผ่าน QC 315** (ขวา 185 / ซ้าย 130)

QC ตรวจแยกทีละขา: `usable` = residual ของ pelvis และ RRA ผ่าน (ใช้ร่วมกันทั้ง trial) + reserve ของขานั้นผ่าน ขาที่ไม่ผ่านไม่ทำให้อีกขาถูกตัด

| ส่วน | ขนาด | เนื้อหา |
|---|---|---|
| `X_angles` | N × 64 × 13 | สะโพก 3, เข่า 3, ข้อเท้า 1, เชิงกราน 3, ลำตัว 3 (องศา, จาก IK) |
| `X_grf` | N × 64 × 3 | แรงพื้นขานั้น: แนวดิ่ง, หน้า-หลัง, ข้าง (× น้ำหนักตัว) |
| `X_static` | N × 4 | มวล, ส่วนสูง, ความยาวขา, เพศ |
| `Y_force` | N × 64 × 8 | แรงกล้ามเนื้อ (× น้ำหนักตัว): bflh, semiten, semimem, vaslat, vasmed, recfem, gasmed, soleus |
| `Y_mtu` | N × 64 × 8 | MTU strain ของ 8 มัดเดียวกัน |
| `dl_meta.csv` | N แถว | sub, trial, group, fatigued, side, limb, phase_ms, usable (ของขานั้น) |

ขาซ้ายถูก mirror ให้เหมือนขาขวา · **ต้องแบ่ง train/test ตามคน (`sub`) เสมอ** ห้ามแบ่งตาม trial

---

## ตัวอย่างผลลัพธ์

**OpenSim, sub01 (control), DJ หลังเมื่อยล้า** (วัดจริง ก่อนปรับช่วงเวลาเป็นช่วงซับแรง)

RRA residual (`outputs/rra_s01_DJ_f_t2/rra_qc.csv`): ผ่านเกณฑ์ Hicks ทุกข้อ

| | ค่าสูงสุด | เกณฑ์ |
|---|---|---|
| residual force (x/y/z) | 1.5 / 6.0 / 5.9 N | < 157 N |
| residual moment (tilt/list/rot) | 5.8 / 11.2 / 10.6 N·m | < 29 N·m |
| มุมที่ RRA เปลี่ยนมากสุด | 2.2° (lumbar_extension) | < 5° |

แรงกล้ามเนื้อสูงสุด (2 trial, `outputs/results_preview.png`)

| กล้ามเนื้อ | แรงสูงสุด (× BW) | เมื่อไร |
|---|---|---|
| semimembranosus (hamstring) | ~1.5 | ก่อนแตะพื้นเล็กน้อย (เตรียมรับแรง) |
| biceps femoris LH | ~0.6 | ก่อนแตะพื้น |
| vastus lateralis (quad) | 7-9 | 80-120 ms |
| vastus medialis | 4.5-5.3 | 80-100 ms |
| soleus | 5-9 | 50-120 ms |

**ML/DL (`outputs/dl_results.csv`)** — ยังไม่ได้รัน ตารางนี้แสดงแค่รูปแบบไฟล์ ไม่ใช่ผลจริง

| model | features | muscle | rmse_mean (BW) | nrmse_mean (%) | r_mean | peak_err_mean (BW) |
|---|---|---|---|---|---|---|
| mean | angles | vaslat | … | … | … | … |
| xgb | angles | vaslat | … | … | … | … |
| cnn | angles | vaslat | … | … | … | … |
| cnn | angles+grf | vaslat | … | … | … | … |

ค่าเฉลี่ย ± SD ข้าม 5 fold (แยกตามคน) · ไฟล์ `dl_pred_<model>_<features>.npz` เก็บค่าทำนายไว้ตรวจ bias ข้ามกลุ่ม (E4) และ ACL × fatigue (E5)

---

## งานของนักศึกษา: dataset มุมข้อต่อ (IK อย่างเดียว)
- `landing_dataset.py` ★ แก้กล่อง "ปรับตรงนี้" (`SUBJECTS`, `TASK`, `IK_ERR_OK`, `MARKER_WEIGHT`) แล้วกด Run ▷
- ผล: `outputs/landing_dataset_<เลข>.csv` (1 แถว = 1 trial) + `_settings.txt` ค่าที่ใช้รอบนั้น
- ใช้เวลาประมาณ 4–5 นาทีต่อคน แบ่งคนกันรันคนละเครื่อง แล้วค่อยรวม csv
- csv ที่ใช้ `MARKER_WEIGHT` ต่างกัน ห้ามรวมกัน
- trial ที่ `ik_ok = False` ห้ามลบ ให้ใช้คอลัมน์นี้กรองออกแทน และต้องรายงานว่าตัดไปกี่ trial

---

## ไฟล์

| ไฟล์ | ทำอะไร |
|---|---|
| `batch.py` | ★ รัน pipeline OpenSim ทุก trial + `collect` รวมผล |
| `fetch_dj.py` | ดึง c3d จาก Figshare เฉพาะที่ใช้ (`TASK=SLH` สำหรับท่าอื่น) |
| `landing_ik.py` | scale (มวลจาก force plate) + IK |
| `muscle_forces.py` | GRF → SO (ใช้ kinematics จาก RRA ถ้ามี) |
| `rra.py` | ลด residual (RRA) + QC |
| `so_qc.py` | QC ผล SO (inverse dynamics, reserve, saturation) |
| `muscle_strain.py` | แรง, MTU / fiber strain, negative work, `window.csv` |
| `build_dl_dataset.py` | ★ dataset ML/DL |
| `train_baselines.py` | ★ baseline + ฟังก์ชันกลาง (fold, metric) |
| `train_dl.py` | ★ 1D-CNN / GRU |
| `stage1_stats.py` | LMM + SPM1d |
| `compare_ik.py` | เทียบ IK กับมุมของผู้แต่ง dataset (ผ่าน: < 1°) |
| `landing_dataset.py` | dataset มุมข้อต่อสำหรับนักศึกษา |
| `animate_landing.py` | ฟังก์ชันช่วยอ่านไฟล์ + หาช่วงซับแรง |
| `data_acl_landing/` | โมเดล, setup, `participant_log.xlsx`, `meta/subjects.csv` (**ห้ามแก้**) |

---

## ⚠️ ข้อควรระวัง
- ใช้เฉพาะ `usable = True` · รายงานจำนวนขา/trial ที่ตัดทิ้งเสมอ (ล่าสุดตัด 171 จาก 486 ขา)
- เปลี่ยน `FMAX_SCALE` / `STRENGTH` แล้ว ห้ามรวมผลกับรอบก่อน
- แรงกล้ามเนื้อมาจากการจำลอง (ไม่มี EMG ใน dataset) → โมเดล DL ทำนาย "OpenSim" ไม่ใช่ร่างกายจริง
- ทิศของแล็บ: ผู้ทดลองหันตามแกน z ของแล็บ → IK `pelvis_rotation` ≈ −90° และ `pelvis_list` คือการโน้มหน้า-หลัง,
  `pelvis_tilt` คือการเอียงข้าง (`build_dl_dataset.py` จัดการให้แล้ว)
- อ้างอิง dataset: Calisti, Mohr, Federolf (2025) Sci Data, doi:10.6084/m9.figshare.28890545

## ใช้ AI ช่วย
ก๊อป `AI_CONTEXT.md` ทั้งไฟล์ไปวางในแชต AI เป็นข้อความแรก แล้วค่อยถาม
