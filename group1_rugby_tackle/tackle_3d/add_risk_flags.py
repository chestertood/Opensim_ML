"""Add rough, RELATIVE risk flags to a tackle3d dataset CSV (no new simulation needed).

risk_<region> = peak load of the carrier / (reference tolerance * CAL).  >= 1 means "load above the reference value".
This is a ranking aid, NOT an injury prediction: references come from car-crash / cadaver studies.
Contact forces are calibrated against one benchmark (calibrate.py: 50 kg bag, Seminati 2015, IMU 8.8 g = 4.3 kN), so CAL = 1.
Run:  python add_risk_flags.py [dataset.csv]      (default: newest outputs/tackle3d_dataset_*.csv)
Writes <name>_risk.csv (+ <name>_risk.xlsx if openpyxl is installed). The input file is never changed.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

# ========================= ปรับตรงนี้ =========================
CAL = 1.0              # ตัวปรับแก้แรง: 1 = ไม่ปรับ (calibrate.py 2026-12-16 ยืนยันแรงตรงกับ bag IMU). เดิม 2.5 = เดาก่อน calibrate
CAL_HEAD = 1.0         # ตัวปรับแก้ของ HIC15 (ยังไม่มีข้อมูล เลยไม่ปรับ)
BRIC_LIMIT = 0.5       # BrIC ที่ถือว่าเสี่ยง (ตั้งเอง: 1.0 = ~50% AIS4+ ตาม Takhounts 2013 ซึ่งรุนแรงกว่า concussion มาก; ตรวจเปเปอร์ก่อนอ้าง)
# region: (คอลัมน์, ค่าอ้างอิง, ชนิดการบาดเจ็บที่เกณฑ์นั้นอ้างถึง, ใช้ CAL ไหม)
REGIONS = {
    "thigh_knee": ("contact_thigh_knee_N", 7590.0, "femur fracture / knee-thigh-hip injury", CAL),   # femur เฉลี่ย 7.59 kN, FMVSS 208 = 10 kN
    "shoulder":   ("contact_shoulder_N",   2916.0, "clavicle fracture / AC separation",       CAL),   # Marth 2002, 1 จุดข้อมูล (มั่นใจต่ำ)
    "head":       ("hic15",                 700.0, "head injury proxy (concussion risk, not validated)", CAL_HEAD),   # HIC15 700 = เกณฑ์รถยนต์
    "brain_rot":  ("bric",                  BRIC_LIMIT, "rotational brain injury (BrIC, concussion-relevant)", 1.0),
    "neck":       ("neck_nij",              1.0,    "neck injury (Nij, FMVSS 208 limit 1.0)",        1.0),
}
# ไม่มีเกณฑ์แรงที่ใช้ได้: อก (ต้องการระยะยุบ), คอ (ต้องการ Nij/โมเมนต์) จึงไม่ถูกประเมิน
# =============================================================


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join("outputs", "tackle3d_dataset_*.csv")))[-1]
    d = pd.read_csv(src)
    d = d[d["error"].isna()] if "error" in d else d
    d["no_contact"] = d["contact_total_N"] <= 0   # no player-player contact in the window: drop before ML
    names = [r for r, (col, *_) in REGIONS.items() if col in d]   # bric / neck_nij only in datasets from 2026-12-17 on
    skipped = [r for r in REGIONS if r not in names]
    if skipped:
        print(f"no column for {skipped}: dataset made before these outputs existed, skipped")
    for r in names:
        col, ref, _, cal = REGIONS[r]
        d[f"risk_{r}"] = (d[col] / (ref * cal)).round(3)
    ratios = d[[f"risk_{r}" for r in names]]
    d["risk_top_region"] = np.where(ratios.max(axis=1) >= 1, ratios.idxmax(axis=1).str.replace("risk_", "", regex=False), "")
    d["possible_injury"] = ["; ".join(REGIONS[r][2] for r in names if row[f"risk_{r}"] >= 1) for _, row in d.iterrows()]
    d["any_flag"] = d["possible_injury"] != ""

    base = os.path.splitext(src)[0] + "_risk"
    d.to_csv(base + ".csv", index=False)
    summ = pd.DataFrame([dict(region=r, reference=REGIONS[r][1] * REGIONS[r][3], injury_type=REGIONS[r][2],
                              n_flag=int((d[f"risk_{r}"] >= 1).sum()), pct_flag=round((d[f"risk_{r}"] >= 1).mean() * 100, 1),
                              median_ratio=round(d[f"risk_{r}"].median(), 2), max_ratio=round(d[f"risk_{r}"].max(), 2)) for r in names])
    print(f"{src}: {len(d)} rows, CAL={CAL}, CAL_HEAD={CAL_HEAD}, any flag {int(d['any_flag'].sum())} ({d['any_flag'].mean() * 100:.0f}%)")
    print(summ.to_string(index=False))
    try:
        with pd.ExcelWriter(base + ".xlsx", engine="openpyxl") as w:
            summ.to_excel(w, sheet_name="summary", index=False)
            d.round(3).to_excel(w, sheet_name="data", index=False)
            for ws in w.sheets.values():
                ws.freeze_panes = "A2"
                ws.auto_filter.ref = ws.dimensions
                for c in ws.columns:
                    ws.column_dimensions[c[0].column_letter].width = max(10, min(32, len(str(c[0].value)) + 3))
        print("saved", base + ".xlsx")
    except ImportError:
        print("openpyxl not installed: wrote CSV only")
    print("saved", base + ".csv")


if __name__ == "__main__":
    main()
