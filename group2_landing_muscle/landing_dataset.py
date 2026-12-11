"""Landing dataset (group 2): fetch -> scale + IK every trial -> one row per trial -> outputs/landing_dataset_<k>.csv

วิธีใช้: แก้ค่าในกล่อง "ปรับตรงนี้" ข้างล่าง -> กด Run (หรือ python landing_dataset.py)
ผล: outputs/landing_dataset_<เลข>.csv (1 แถว = 1 trial) + landing_dataset_<เลข>_settings.txt (ค่าที่ใช้รอบนั้น)

Row = subject info (participant_log.xlsx) + IK quality + peak joint angles + peak vertical GRF.
A trial that fails is kept as a row with `error`. Peaks are over the whole trial (both landings + the jump between).
ponytail: whole-trial peaks; cut to the first landing (GRF > 20 N, like muscle_forces.py) if only impact matters.
"""
import glob
import os
import subprocess
import sys

import numpy as np
import opensim as osim
import pandas as pd

import landing_ik as L
from animate_landing import load

# ========================= ปรับตรงนี้ แล้วกด Run =========================
SUBJECTS = ["s02", "s04"]   # คนที่จะรัน เช่น ["s02", "s11"] หรือ ["all"] = ทุกคน (~4-5 นาที/คน)
                            # control: s01 02 04 06-10 14-17 19 21-24 26 28 30 34
                            # ACL    : s11-13 18 20 25 27 29 31-33 35-44
                            # (s03 ไม่มี static.c3d ในชุดข้อมูล -> scale ไม่ได้ ได้แถว error)
TASK = "DJ"                 # ท่ากระโดด: "DJ" drop jump (หลัก) | "CMJ" | "SLH" | "MRH" | "COH"
IK_ERR_OK = 4.0             # cm: เกณฑ์ผ่าน IK (marker error สูงสุด) -> คอลัมน์ ik_ok
MARKER_WEIGHT = {           # น้ำหนักของ marker ใน IK: มาก = IK พยายามตามมากขึ้น, 0 = ไม่ใช้ marker นั้น
    # ว่างไว้ = ใช้ค่าเดิม (กระดูก 5, ต้นขา/หน้าแข้ง 2, แขน 1). ตัวอย่าง:
    # "RTHI1": 0, "LTHI1": 0,     # ปิด marker ต้นขา (สั่นตอนกระแทก)
    # "RFIN": 0, "LFIN": 0,       # ปิด marker นิ้วมือ (ไม่เกี่ยวกับขา)
}
# =====================================================================

osim.Logger.setLevelString("error")  # hide the ~80 "Couldn't find file *.vtp" lines per trial (3D display meshes only)
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(L.DATA, "Kinematic_data", "Raw_c3d_files")


def participants():
    """Both tables of participant_log.xlsx (control on top, ACL below) -> one DataFrame indexed by 'sub01'..."""
    x = pd.read_excel(os.path.join(L.DATA, "participant_log.xlsx"), header=None)
    x = x[x[0].astype(str).str.strip().str.match(r"sub\d+$")]
    side = {1: "r", 2: "l"}  # participant_log codes legs right=1, left=2 (labeling_*.xlsx use other codes)
    d = pd.DataFrame({"sub": x[0].str.strip(), "group": x[1].map({1: "ACL", 2: "control"}),
                      "sex": x[2].map({1: "F", 2: "M"}), "age": x[3], "height_m": x[4].astype(float),
                      "mass_kg": x[5].astype(float), "leg_cm": x[7],
                      "dominant_leg": x[15].map(side),
                      "fatigued_leg": x[16].map(side),   # fatigue protocol was single-leg; ACL group: = injured leg
                      "acl_leg": x[20].map(side),        # NaN = control
                      "acl_reconstructed": x[22].map({1: True, 2: False}),
                      "graft": x[23].map({1: "PT", 2: "STG", 3: "QT"}),
                      "years_since_injury": x[26]})
    return d.set_index("sub")


def next_csv():
    """outputs/landing_dataset_1.csv, _2, ...: first unused number, so every run writes its own new file."""
    i = 1
    while os.path.exists(os.path.join(L.OUT, f"landing_dataset_{i}.csv")):
        i += 1
    return os.path.join(L.OUT, f"landing_dataset_{i}.csv")


def trial_row(trial, mass):
    """Read the IK / marker-error / GRF files of one finished trial -> dict of numbers."""
    err_new = os.path.join(L.OUT, trial + "_ik_marker_errors.sto")
    os.replace(os.path.join(L.OUT, "_ik_marker_errors.sto"), err_new)  # IK always writes this name; keep one per trial
    _, e = load(err_new)
    cols, q = load(os.path.join(L.OUT, trial + "_ik.mot"))
    q = pd.DataFrame(q, columns=cols)
    gcols, g = load(os.path.join(L.OUT, trial + "_grf.mot"))
    g = pd.DataFrame(g, columns=gcols)
    fz = g["f1_2"].fillna(0) + g["f2_2"].fillna(0)   # y = vertical after landing_ik's z-up -> y-up rotation
    r = dict(ik_err_rms_median_cm=np.median(e[:, 2]) * 100, ik_err_max_cm=e[:, 3].max() * 100)
    r["ik_ok"] = r["ik_err_max_cm"] < IK_ERR_OK
    for s in "rl":
        r[f"knee_flex_max_{s}"] = q[f"knee_angle_{s}"].max()
        r[f"hip_flex_max_{s}"] = q[f"hip_flexion_{s}"].max()
        r[f"ankle_min_{s}"] = q[f"ankle_angle_{s}"].min()
        r[f"ankle_max_{s}"] = q[f"ankle_angle_{s}"].max()
        r[f"knee_add_range_{s}"] = q[f"knee_adduction_{s}"].max() - q[f"knee_adduction_{s}"].min()
    r["grf_plate1_kN"] = g["f1_2"].max() / 1000
    r["grf_plate2_kN"] = g["f2_2"].max() / 1000
    r["grf_total_xBW"] = fz.max() / (mass * 9.81)
    return r


def ik_setup(csv):
    """Copy of setup_IK_default.xml with MARKER_WEIGHT applied (unknown marker name -> stop, typo guard)."""
    tool = osim.InverseKinematicsTool(L.IK_SETUP)
    tasks = tool.getIKTaskSet()
    for name, w in MARKER_WEIGHT.items():
        if tasks.getIndex(name) < 0:
            sys.exit(f"MARKER_WEIGHT: no marker '{name}' in setup_IK_default.xml")
        t = tasks.get(name)
        t.setWeight(float(w))
        t.setApply(w > 0)
    path = csv[:-4] + "_ik_setup.xml"
    tool.printToXML(path)
    return path


def main():
    info = participants()
    subs = ["s" + s[3:] for s in info.index] if SUBJECTS == ["all"] else SUBJECTS
    bad = [s for s in subs if "sub" + s[1:] not in info.index]
    if bad:
        sys.exit(f"ไม่มี subject {bad} ใน participant_log.xlsx")
    os.makedirs(L.OUT, exist_ok=True)
    csv = next_csv()
    settings =f"SUBJECTS = {subs}\nTASK = {TASK!r}\nIK_ERR_OK = {IK_ERR_OK} cm\nMARKER_WEIGHT = {MARKER_WEIGHT}\n"
    open(csv[:-4] + "_settings.txt", "w", encoding="utf-8").write(settings)
    L.IK_SETUP = ik_setup(csv)
    print(f"{len(subs)} subjects -> {csv}\n{settings}", flush=True)
    for s in subs:
        sub = "sub" + s[1:]
        p = info.loc[sub]
        pattern = os.path.join(RAW, sub, f"{s}_{TASK}_*.c3d")
        if not glob.glob(pattern):
            subprocess.run([sys.executable, os.path.join(HERE, "fetch_dj.py"), "get", s], check=True,
                           env={**os.environ, "TASK": TASK})
        trials = sorted(os.path.basename(f)[:-4] for f in glob.glob(pattern))
        try:
            model = L.scale(sub, p.mass_kg, p.height_m)  # once per subject
        except Exception as ex:  # e.g. sub03 has no static.c3d -> every trial gets this error row
            model = ex
        for t in trials:
            row = dict(sub=sub, trial=t, fatigued="_f_" in t, **p.to_dict())
            try:
                if isinstance(model, Exception):
                    raise model
                L.ik(t, model)
                row.update(trial_row(t, p.mass_kg))
            except Exception as ex:  # keep the failed trial in the table, do not stop the whole run
                row["error"] = f"{type(ex).__name__}: {ex}"[:200]
            pd.DataFrame([row]).to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)
            print(f"{t}: IK max {row.get('ik_err_max_cm', float('nan')):.1f} cm, "
                  f"knee {row.get('knee_flex_max_r', float('nan')):.0f}/{row.get('knee_flex_max_l', float('nan')):.0f} deg, "
                  f"GRF {row.get('grf_total_xBW', float('nan')):.1f} BW {row.get('error', '')}", flush=True)
    d = pd.read_csv(csv)
    assert len(d) > 0, "no trial written"
    print(f"\n{len(d)} trials, IK ok {int(d.get('ik_ok', pd.Series(dtype=bool)).sum())}, "
          f"failed {int(d['error'].notna().sum()) if 'error' in d else 0}")


if __name__ == "__main__":
    main()
