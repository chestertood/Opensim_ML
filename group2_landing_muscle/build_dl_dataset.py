"""DL dataset: one sample = one leg in one landing. Input = joint angles (+ GRF, body), target = muscle force curves.

    python batch.py collect          # first: outputs/stage1_qc.csv (QC flags per leg)
    python build_dl_dataset.py       # -> outputs/dl_dataset.npz + outputs/dl_meta.csv

Time axis: IC - 50 ms .. peak knee flexion of THAT leg (absorption phase), resampled to N_T points
(variable duration -> % of phase; the real duration is kept as phase_ms).
Input angles come from IK (what a camera / marker system gives), filtered like the pipeline (15 Hz) -
not from RRA, which needs force plates. Targets come from SO on RRA kinematics.
Left-leg samples are mirrored to look like right legs: frontal/transverse pelvis-trunk angles and the
medio-lateral GRF change sign; pelvis_rotation has the lab heading (-90 deg) removed (leg-local hip/knee angles are already side-symmetric in the model).

npz arrays:
  X_angles (N, N_T, 13)  ANGLES             X_grf (N, N_T, 3)  vertical, antero-posterior, medio-lateral (x BW)
  X_static (N, 4)        STATIC             Y_force (N, N_T, 8)  MUSCLES (x BW)   Y_mtu (N, N_T, 8)  MTU strain
dl_meta.csv: one row per sample (sub, trial, group, fatigued, side, limb, usable, ...) - split train/test by `sub`.
"""
import glob
import os

import numpy as np
import opensim as osim
import pandas as pd
from scipy.signal import butter, filtfilt

from animate_landing import OUT, load

HERE = os.path.dirname(os.path.abspath(__file__))
N_T = 64
PRE = 0.05  # s before IC
LOWPASS = 15.0
LEG = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "knee_adduction", "knee_rotation", "ankle_angle"]
TRUNK = ["pelvis_tilt", "pelvis_list", "pelvis_rotation", "lumbar_extension", "lumbar_bending", "lumbar_rotation"]
ANGLES = LEG + TRUNK
# Subjects face the lab z axis -> IK pelvis_rotation ~ -90 deg (heading). With the model's tilt-list-rotation
# order that makes pelvis_list the SAGITTAL lean (+12..21 deg) and pelvis_tilt the FRONTAL obliquity (sub01/02/04).
# Lumbar angles are pelvis->torso, not affected. Frontal + transverse angles flip sign for left-leg samples.
HEADING = -90.0  # deg, removed from pelvis_rotation (lab set-up, same for every trial)
MIRROR = {"pelvis_tilt", "pelvis_rotation", "lumbar_bending", "lumbar_rotation"}
MUSCLES = ["bflh", "semiten", "semimem", "vaslat", "vasmed", "recfem", "gasmed", "soleus"]
STATIC = ["mass_kg", "height_m", "leg_m", "female"]

subj = pd.read_csv(os.path.join(HERE, "data_acl_landing", "meta", "subjects.csv")).set_index("sub")
qc = pd.read_csv(os.path.join(OUT, "stage1_qc.csv")).set_index("trial")
osim.Logger.setLevelString("error")
mass = {}


def body_mass(sub):  # force-plate mass the model was scaled with (participant log is off by up to 7 kg)
    if sub not in mass:
        m = osim.Model(os.path.join(OUT, sub + "_scaled.osim"))
        mass[sub] = m.getTotalMass(m.initSystem())
    return mass[sub]


Xa, Xg, Xs, Yf, Ym, meta = [], [], [], [], [], []
for wfile in sorted(glob.glob(os.path.join(OUT, "so_*", "window.csv"))):
    so = os.path.dirname(wfile)
    trial = os.path.basename(so)[3:]
    if trial not in qc.index or not os.path.exists(os.path.join(so, "muscle_summary.csv")):
        continue
    sub = "sub" + trial[1:3]
    s_info, q_info, win = subj.loc[sub], qc.loc[trial], pd.read_csv(wfile).iloc[0]
    bw = body_mass(sub) * 9.81
    qh, q = load(os.path.join(OUT, trial + "_ik.mot"))
    q[:, 1:] = filtfilt(*butter(3, LOWPASS / (0.5 / np.median(np.diff(q[:, 0])))), q[:, 1:], axis=0)
    gh, g = load(os.path.join(so, trial + "_grf_named.mot"))
    ts = pd.read_csv(os.path.join(so, "muscle_ts.csv.gz"))
    ts["t"] = ts.t_ic + win.ic
    sides = "rl" if q_info.landing_leg == "both" else q_info.landing_leg
    for s in sides:
        tg = np.linspace(win.ic - PRE, win[f"end_{s}"], N_T)
        ang = []
        for a in ANGLES:
            col = q[:, qh.index(a if a in TRUNK else f"{a}_{s}")] - (HEADING if a == "pelvis_rotation" else 0)
            ang.append(np.interp(tg, q[:, 0], col) * (-1 if s == "l" and a in MIRROR else 1))
        # lab x = medio-lateral (feet are apart along x), z = antero-posterior
        grf = [np.interp(tg, g[:, 0], g[:, gh.index(f"{s}_ground_force_v{k}")]) / bw for k in "yzx"]
        if s == "l":
            grf[2] = -grf[2]
        yf, ym = [], []
        for mus in MUSCLES:
            d = ts[ts.muscle == f"{mus}_{s}"]
            yf.append(np.interp(tg, d.t, d.force_bw))
            ym.append(np.interp(tg, d.t, d.mtu_strain))
        Xa.append(np.array(ang).T)
        Xg.append(np.array(grf).T)
        Xs.append([body_mass(sub), s_info.height_m, s_info.leg_cm / 100, float(s_info.sex == "F")])
        Yf.append(np.array(yf).T)
        Ym.append(np.array(ym).T)
        index_leg = s_info.acl_leg if s_info.group == "ACL" else s_info.fatigued_leg
        meta.append(dict(sub=sub, trial=trial, task=q_info.task, group=s_info.group, fatigued=bool(q_info.fatigued),
                         side=s, limb="index" if s == index_leg else "contralateral",
                         phase_ms=(win[f"end_{s}"] - win.ic) * 1000, usable=bool(q_info[f"usable_{s}"]),
                         usable_strict=bool(q_info[f"usable_strict_{s}"])))

if not meta:
    raise SystemExit("no finished trials: run batch.py, then python batch.py collect")
meta = pd.DataFrame(meta)
np.savez_compressed(os.path.join(OUT, "dl_dataset.npz"), X_angles=np.array(Xa), X_grf=np.array(Xg),
                    X_static=np.array(Xs), Y_force=np.array(Yf), Y_mtu=np.array(Ym),
                    angles=ANGLES, muscles=MUSCLES, static=STATIC, grf=["vertical", "ap", "ml"])
meta.to_csv(os.path.join(OUT, "dl_meta.csv"), index=False)
print(f"{len(meta)} samples ({int(meta.usable.sum())} usable) from {meta['sub'].nunique()} subjects "
      f"{meta.groupby('group')['sub'].nunique().to_dict()}; X_angles {np.array(Xa).shape}, Y_force {np.array(Yf).shape}")
