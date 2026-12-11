"""QC of a static-optimization run (muscle_forces.py) in the analysis window IC -50 ms .. peak knee flexion.

    python so_qc.py s01_DJ_t1 sub01

Runs Inverse Dynamics on the same kinematics + GRF (net joint moments), then checks (Hicks 2015):
  pelvis residuals: force < 5% peak GRF, moment < 1% COM height x peak GRF
  leg reserves    : < 5% of the peak net joint moment of that coordinate
  saturation      : share of window frames with activation > 0.99, per muscle (reported, not pass/fail)
Writes outputs/so_<trial>/so_qc.csv (one row per checked item).
"""
import os
import sys

import numpy as np
import opensim as osim
import pandas as pd

from animate_landing import OUT, absorption_end, load

GUIDE_MOMENT = 50.0  # N*m
trial, sub = sys.argv[1:3]
so = os.path.join(OUT, "so_" + trial)
rra_dir = os.path.join(OUT, "rra_" + trial)
use_rra = os.path.exists(os.path.join(rra_dir, sub + "_rra.osim"))
model_file = os.path.join(rra_dir, sub + "_rra.osim") if use_rra else os.path.join(OUT, sub + "_scaled.osim")
setup = open(os.path.join(so, "setup_so.xml")).read()
q_file = setup.split("<coordinates_file>")[1].split("<")[0]
lp = float(setup.split("<lowpass_cutoff_frequency_for_coordinates>")[1].split("<")[0])
osim.Logger.setLevelString("error")

gh, g = load(os.path.join(so, trial + "_grf_named.mot"))
fz = g[:, gh.index("r_ground_force_vy")] + g[:, gh.index("l_ground_force_vy")]
on = g[np.argmax(fz > 20), 0]
a0, a1 = on - 0.05, max(absorption_end(os.path.join(OUT, trial + "_ik.mot"), on).values())
peak_grf = fz[(g[:, 0] >= a0) & (g[:, 0] <= a1)].max()

# --- inverse dynamics on the same inputs
idt = osim.InverseDynamicsTool()
idt.setModelFileName(model_file)
idt.setCoordinatesFileName(q_file)
idt.setLowpassCutoffFrequency(lp)
idt.setExternalLoadsFileName(os.path.join(so, "external_loads.xml"))
idt.setStartTime(a0)
idt.setEndTime(a1)
idt.setResultsDir(so)
idt.setOutputGenForceFileName("inverse_dynamics.sto")
excl = osim.ArrayStr()
excl.append("Muscles")
excl.append("Actuators")
idt.setExcludedForces(excl)
idt.run()
ih, idm = load(os.path.join(so, "inverse_dynamics.sto"))

fh, frc = load(os.path.join(so, f"{trial}_StaticOptimization_force.sto"))
ah, act = load(os.path.join(so, f"{trial}_StaticOptimization_activation.sto"))
w = (frc[:, 0] >= a0) & (frc[:, 0] <= a1)
# frames where Ipopt gave up (max iterations): their forces are not a solution -> left out of the checks, counted
log = os.path.join(so, "so.log")
fail_t = [float(x.split("time =")[1].split()[0].rstrip("."))
          for x in (open(log).read().splitlines() if os.path.exists(log) else []) if "could not find a solution" in x]
failed = np.zeros(len(frc), bool)
for ft in fail_t:
    failed |= np.isclose(frc[:, 0], ft, atol=5e-4)
print(f"  optimizer failures in window: {int((failed & w).sum())} of {int(w.sum())} frames {[round(x, 4) for x in fail_t]}")
w &= ~failed
m = osim.Model(model_file)
com_h = m.calcMassCenterPosition(m.initSystem())[1]
rows = [dict(item="optimizer", kind="failed frames", peak=float((failed & (frc[:, 0] >= a0) & (frc[:, 0] <= a1)).sum()),
             limit=np.nan, ok=np.nan)]
for n in fh:
    if not n.startswith("reserve_"):
        continue
    c = n[len("reserve_"):]
    peak = np.abs(frc[w, fh.index(n)]).max()
    if c in ("pelvis_tx", "pelvis_ty", "pelvis_tz"):
        lim, kind = 0.05 * peak_grf, "residual force"
    elif c.startswith("pelvis"):
        lim, kind = 0.01 * com_h * peak_grf, "residual moment"
    elif c.startswith(("knee_add", "knee_rot")):
        continue  # strong "passive" actuators by design (ligaments/bone), not reserves
    else:
        col = [x for x in ih if x.startswith(c + "_")]
        if not col:
            continue
        lim, kind = 0.05 * np.abs(idm[:, ih.index(col[0])]).max(), "leg reserve"
    over = int((np.abs(frc[w, fh.index(n)]) > lim).sum())
    # ok = Hicks 2015 (strict); ok_guide = OpenSim RRA guide, residual moment max < 50 N*m "good" (Hicks' 1% COM height
    # x peak GRF is only ~14 N*m for single-leg landings). Stats use ok_guide, strict subset = sensitivity analysis.
    guide = peak < max(lim, GUIDE_MOMENT) if kind == "residual moment" else peak < lim
    rows.append(dict(item=c, kind=kind, peak=peak, limit=lim, ok=peak < lim, ok_guide=guide, frames_over=over))
q = pd.DataFrame(rows)
for _, r in q[q.kind != "failed frames"].iterrows():
    print(f"  {r['kind']:15s} {r['item']:18s} {r['peak']:7.1f}  limit {r['limit']:6.1f}  "
          f"{'PASS' if r['ok'] else 'FAIL'}{'' if r['ok'] else f' ({int(r.frames_over)} frames over)'}")
leg = [n for n in ah[1:] if n.endswith(("_r", "_l")) and not n.startswith("reserve")]
wa = (act[:, 0] >= a0) & (act[:, 0] <= a1)
sat = {n: float((act[wa, ah.index(n)] > 0.99).mean()) for n in leg}
top = sorted(sat.items(), key=lambda x: -x[1])[:8]
print(f"  activation > 0.99 (share of window): {[(n, round(v, 2)) for n, v in top]}")
q = pd.concat([q, pd.DataFrame([dict(item=n, kind="saturation", peak=v, limit=np.nan, ok=np.nan) for n, v in sat.items()])])
q.insert(0, "trial", trial)
q.to_csv(os.path.join(so, "so_qc.csv"), index=False)
print(f"{'ALL PASS' if q.ok.dropna().astype(bool).all() else 'FAIL'}: residuals + leg reserves ({'RRA' if use_rra else 'IK'} kinematics)")
