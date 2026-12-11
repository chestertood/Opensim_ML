"""Residual Reduction (RRA) for the first landing: make kinematics + torso COM consistent with the measured GRF.

    python rra.py s01_DJ_t1 sub01        (run muscle_forces.py on the trial first: it writes the GRF files used here)

In : outputs/<sub>_scaled.osim, <trial>_ik.mot, so_<trial>/<trial>_grf_named.mot + external_loads.xml
Out: outputs/rra_<trial>/  <sub>_rra.osim (torso COM moved), <trial>_Kinematics_q.sto (adjusted kinematics),
     <trial>_Actuation_force.sto (residuals), setup_rra.xml; prints residuals vs Hicks 2015 thresholds.
Pelvis translations get weak, expensive actuators (residuals), every joint a strong cheap one,
so RRA prefers to change kinematics a little rather than use the residuals.
"""
import os
import shutil
import sys

import numpy as np
import opensim as osim
import pandas as pd
from scipy.signal import butter, filtfilt

from animate_landing import OUT, absorption_end, load

PAD, LOWPASS, FZ_MIN = 0.05, 15.0, 20.0   # same window / filter as muscle_forces.py
LEAD = 0.15  # s of tracking before IC
TAIL = 0.15  # s of tracking after the absorption phase
RESIDUAL_FORCE, RESIDUAL_MOMENT = 2.0, 1.0  # optimal force of pelvis residual actuators (small = expensive)
# RRA finds the residuals by these names to move the torso COM (pelvis translations are ground-frame;
# tilt/list/rotation ~ ground z/x/y moments while the pelvis is near upright)
TRACK_W = {"ankle_angle": 50, "knee_angle": 5, "hip_flexion": 5}  # CMC tracking weight by coordinate (rest: 2)
RES_NAME = {"pelvis_tx": "FX", "pelvis_ty": "FY", "pelvis_tz": "FZ",
            "pelvis_list": "MX", "pelvis_rotation": "MY", "pelvis_tilt": "MZ"}

trial, sub = sys.argv[1:3]
so_dir = os.path.join(OUT, "so_" + trial)
grf_file = os.path.join(so_dir, trial + "_grf_named.mot")
if not os.path.exists(grf_file):
    sys.exit(f"run first: python muscle_forces.py {trial} {sub}")
rra_dir = os.path.join(OUT, "rra_" + trial)
os.makedirs(rra_dir, exist_ok=True)
for f in (grf_file, os.path.join(so_dir, "external_loads.xml")):
    shutil.copy(f, rra_dir)
osim.Logger.setLevelString("error")

gh, g = load(grf_file)
fz = g[:, gh.index("r_ground_force_vy")] + g[:, gh.index("l_ground_force_vy")]
t_g = g[:, 0]
on = t_g[np.argmax(fz > FZ_MIN)]
air = (t_g > on + 0.05) & (fz < FZ_MIN)
off_t = t_g[np.argmax(air)] if air.any() else min(on + 0.4, t_g[-1] - PAD)  # SLH: stick landing, no take-off
a_end = max(absorption_end(os.path.join(OUT, trial + "_ik.mot"), on).values())  # QC window end (peak knee flexion)
# lead-in in the air (no GRF) so the start-up transient ends before IC; stop TAIL after absorption (the end drifts)
t0, t1 = on - LEAD, min(off_t + PAD, a_end + TAIL)

model_file = os.path.join(OUT, sub + "_scaled.osim")
model = osim.Model(model_file)
state = model.initSystem()
free = [c for c in model.getCoordinateSet() if not c.getLocked(state) and not c.isDependent(state)]
acts, tasks = [], []
for c in free:
    n = c.getName()
    if n in ("pelvis_tx", "pelvis_ty", "pelvis_tz"):
        opt, lim, w = RESIDUAL_FORCE, 2000, 5
    elif n.startswith("pelvis"):
        opt, lim, w = RESIDUAL_MOMENT, 2000, 5
    elif n.startswith(("arm", "elbow", "pro_sup")):
        opt, lim, w = 100, 10, 1
    else:  # legs, lumbar; ankle tracked hardest + kp 400 (ωn 20 rad/s): at weight 10, kp 100 sub01 SLH ankle drifted 10 deg
        opt, lim, w = 1000, 10, TRACK_W.get(n.rsplit("_", 1)[0], 2)
    acts.append(f'<CoordinateActuator name="{RES_NAME.get(n, n + "_act")}"><coordinate>{n}</coordinate><optimal_force>{opt}</optimal_force>'
                f"<min_control>{-lim}</min_control><max_control>{lim}</max_control></CoordinateActuator>")
    tasks.append(f'<CMC_Joint name="{n}"><on>true</on><weight>{w} {w} {w}</weight><active>true false false</active>'
                 f"<kp>400 1 1</kp><kv>40 1 1</kv><coordinate>{n}</coordinate></CMC_Joint>")
wrap = '<?xml version="1.0" encoding="UTF-8"?>\n<OpenSimDocument Version="40000">\n{}\n</OpenSimDocument>\n'
open(os.path.join(rra_dir, "rra_actuators.xml"), "w").write(
    wrap.format('<ForceSet name="rra"><objects>\n' + "\n".join(acts) + "\n</objects></ForceSet>"))
open(os.path.join(rra_dir, "rra_tasks.xml"), "w").write(
    wrap.format('<CMC_TaskSet name="rra"><objects>\n' + "\n".join(tasks) + "\n</objects></CMC_TaskSet>"))

out_model = os.path.join(rra_dir, sub + "_rra.osim")
setup = os.path.join(rra_dir, "setup_rra.xml")
open(setup, "w").write(wrap.format(f"""<RRATool name="{trial}">
  <model_file>{model_file}</model_file>
  <replace_force_set>true</replace_force_set>
  <force_set_files>rra_actuators.xml</force_set_files>
  <results_directory>.</results_directory>
  <initial_time>{t0:.4f}</initial_time>
  <final_time>{t1:.4f}</final_time>
  <solve_for_equilibrium_for_auxiliary_states>false</solve_for_equilibrium_for_auxiliary_states>
  <external_loads_file>external_loads.xml</external_loads_file>
  <desired_kinematics_file>{os.path.join(OUT, trial + "_ik.mot")}</desired_kinematics_file>
  <task_set_file>rra_tasks.xml</task_set_file>
  <lowpass_cutoff_frequency>{LOWPASS}</lowpass_cutoff_frequency>
  <cmc_time_window>0.001</cmc_time_window>
  <use_fast_optimization_target>false</use_fast_optimization_target>
  <adjust_com_to_reduce_residuals>true</adjust_com_to_reduce_residuals>
  <initial_time_for_com_adjustment>{t0:.4f}</initial_time_for_com_adjustment>
  <final_time_for_com_adjustment>{t1:.4f}</final_time_for_com_adjustment>
  <adjusted_com_body>torso</adjusted_com_body>
  <output_model_file>{out_model}</output_model_file>
</RRATool>"""))

cwd = os.getcwd()
os.chdir(rra_dir)
try:
    osim.RRATool(setup).run()
finally:
    os.chdir(cwd)

# --- QC in the ANALYSIS window (IC -50 ms .. peak knee flexion); the RRA run is longer only to give tracking a
# lead-in and its ends drift. Residuals vs Hicks 2015: force < 5% of peak GRF, moment < 1% COM height x peak GRF.
a0, a1 = on - 0.05, a_end
fh, frc = load(os.path.join(rra_dir, f"{trial}_Actuation_force.sto"))
wf = (frc[:, 0] >= a0) & (frc[:, 0] <= a1)
peak_grf = np.max(fz[(t_g >= a0) & (t_g <= a1)])
m = osim.Model(out_model)
com_h = m.calcMassCenterPosition(m.initSystem())[1]
qc = {"trial": trial, "peak_grf_N": peak_grf}
print(f"\nRRA run {t0:.2f}-{t1:.2f} s; QC window {a0:.3f}-{a1:.3f} s, peak GRF {peak_grf:.0f} N, COM height {com_h:.2f} m")
for n in ("pelvis_tx", "pelvis_ty", "pelvis_tz", "pelvis_tilt", "pelvis_list", "pelvis_rotation"):
    v = np.abs(frc[wf, fh.index(RES_NAME[n])]).max()
    lim = 0.05 * peak_grf if n in ("pelvis_tx", "pelvis_ty", "pelvis_tz") else 0.01 * com_h * peak_grf
    qc[f"res_{n}"], qc[f"res_{n}_ok"] = v, v < lim
    print(f"  residual {n:16s} {v:7.1f}  limit {lim:6.1f}  {'PASS' if v < lim else 'FAIL'}")
qh0, q0 = load(os.path.join(OUT, trial + "_ik.mot"))
# RRA tracks IK low-passed at LOWPASS, so compare with that: raw IK has 1-2 frame marker spikes at impact
# (sub01 ankle 5.7 -> -10.4 -> 0.7 deg in 40 ms) that read as a fake ~5 deg "change"
q0[:, 1:] = filtfilt(*butter(3, LOWPASS / (0.5 / np.median(np.diff(q0[:, 0])))), q0[:, 1:], axis=0)
kin = os.path.join(rra_dir, f"{trial}_Kinematics_q.sto")
qh1, q1 = load(kin)
deg = "inDegrees=yes" in open(kin).read(2000)
wq = (q1[:, 0] >= a0) & (q1[:, 0] <= a1)
worst = []
for c in free:
    n = c.getName()
    if n in ("pelvis_tx", "pelvis_ty", "pelvis_tz") or n.startswith(("arm", "elbow", "pro_sup")) or n not in qh1:
        continue
    a = np.interp(q1[wq, 0], q0[:, 0], q0[:, qh0.index(n)])
    b = q1[wq, qh1.index(n)] if deg else np.degrees(q1[wq, qh1.index(n)])
    worst.append((np.abs(b - a).max(), n))
worst.sort(reverse=True)
qc["max_kin_change_deg"], qc["max_kin_change_coord"] = worst[0]
qc["kin_ok"] = worst[0][0] < 5.0  # RRA guide: < 2 good, 2-5 okay, > 5 bad
print("  largest kinematic change (deg; < 2 good, 2-5 okay, > 5 bad):", [(n, round(v, 1)) for v, n in worst[:5]])
pd.DataFrame([qc]).to_csv(os.path.join(rra_dir, "rra_qc.csv"), index=False)
print("saved", rra_dir)
