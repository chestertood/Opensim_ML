"""Our IK vs the dataset authors' IK (Kinematic_data/Joint_angles/<TASK>.mat) for one subject's trials.

    python compare_ik.py s01            # every DJ trial of sub01 that has outputs/<trial>_ik.mot

Window = first landing: first initial contact (authors' IC, filtered vGRF > 20 N) -50 ms .. +200 ms.
Prints RMSD (deg) per coordinate; pass = sagittal hip/knee/ankle RMSD < 5 deg (our own criterion).
Needs data_acl_landing/Kinematic_data/Joint_angles/DJ.mat (545 MB, inside the 6.7 GB Figshare zip).
"""
import os
import sys

import numpy as np
import scipy.io as sio

from animate_landing import OUT, load

HERE = os.path.dirname(os.path.abspath(__file__))
MAT = os.path.join(HERE, "data_acl_landing", "Kinematic_data", "Joint_angles", "DJ.mat")
# IK_column_labels.xlsx (and figures.m) say column 1 = pelvis_list, 2 = pelvis_tilt: swapped. Checked on s01_DJ_t1:
# their col 1 matches our pelvis_tilt to 0.07 deg RMSD, col 2 our pelvis_list to 0.17 deg (15 deg the other way).
LABELS = ["time", "pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz",
          "hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "knee_adduction_r", "knee_rotation_r",
          "knee_angle_r_beta", "ankle_angle_r", "subtalar_angle_r", "mtp_angle_r", "hip_flexion_l", "hip_adduction_l",
          "hip_rotation_l", "knee_angle_l", "knee_adduction_l", "knee_rotation_l", "knee_angle_l_beta", "ankle_angle_l",
          "subtalar_angle_l", "mtp_angle_l", "lumbar_extension", "lumbar_bending", "lumbar_rotation"]  # IK_column_labels.xlsx
SAGITTAL = [f"{j}_{s}" for j in ("hip_flexion", "knee_angle", "ankle_angle") for s in "rl"]
OTHER = [f"{j}_{s}" for j in ("hip_adduction", "hip_rotation", "knee_adduction", "knee_rotation") for s in "rl"] + \
        ["pelvis_tilt", "pelvis_list", "pelvis_rotation", "lumbar_extension", "lumbar_bending", "lumbar_rotation"]
FS = 250.0
PASS_DEG = 5.0


def authors(sub_no):
    """{trial name: (Joint_Angles array, first IC frame index 0-based)} for one subject."""
    d = sio.loadmat(MAT, squeeze_me=True, struct_as_record=False)["DJ"]
    e = d[sub_no - 1]
    if not hasattr(e, "DJ_bil"):
        return {}
    out = {}
    for t in np.atleast_1d(e.DJ_bil.sub_data):
        ic = min(i for i in (t.IC_first_K, t.IC_first_A) if i > 0) - 1  # MATLAB 1-based; earliest plate
        name = os.path.splitext(os.path.basename(t.File))[0]  # "DJ_t1" / "f_DJ_t1" -> "s01_DJ_t1" / "s01_DJ_f_t1"
        name = f"s{sub_no:02d}_" + (name[2:].replace("DJ_", "DJ_f_") if name.startswith("f_") else name)
        out[name] = (np.asarray(t.Joint_Angles, float), ic)
    return out


def compare(trial, ja, ic):
    cols, ours = load(os.path.join(OUT, trial + "_ik.mot"))
    t_a = ja[:, 0]
    w = slice(max(ic - int(0.05 * FS), 0), ic + int(0.2 * FS) + 1)
    tw = t_a[w]
    res = {}
    for c in SAGITTAL + OTHER:
        a = ja[w, LABELS.index(c)]
        o = np.interp(tw, ours[:, 0], ours[:, cols.index(c)])
        res[c] = np.sqrt(np.mean((o - a) ** 2))
    return res, t_a[ic]


def main():
    s = sys.argv[1] if len(sys.argv) > 1 else "s01"
    ref = authors(int(s[1:]))
    rows = []
    for trial, (ja, ic) in sorted(ref.items()):
        if not os.path.exists(os.path.join(OUT, trial + "_ik.mot")):
            continue
        r, t_ic = compare(trial, ja, ic)
        rows.append(r)
        sag = max(r[c] for c in SAGITTAL)
        print(f"{trial:14s} IC {t_ic:.3f}s  sagittal max RMSD {sag:4.1f} deg {'PASS' if sag < PASS_DEG else 'FAIL'}  "
              f"| worst other: {max(OTHER, key=r.get)} {max(r[c] for c in OTHER):.1f} deg")
    assert rows, f"no {s} trial has both authors' angles and outputs/<trial>_ik.mot"
    print("\nmean RMSD (deg) over trials:")
    for c in SAGITTAL + OTHER:
        print(f"  {c:18s} {np.mean([r[c] for r in rows]):5.1f}")


if __name__ == "__main__":
    main()
