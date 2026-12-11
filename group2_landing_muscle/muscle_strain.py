"""Muscle strain + negative work in the landing absorption phase (IC -50 ms .. peak knee flexion of that leg),
from a muscle_forces.py SO run.

    python muscle_strain.py s01_DJ_t1 sub01

Rigid tendon, same assumption SO solves with, so length and force are consistent:
  mtu_strain   = (L_mtu - L_mtu at anatomical pose, all coordinates 0) / that length
  fiber_strain = fiber length / optimal fiber length - 1       (> 0: fiber on descending limb)
  power        = -F * dL_mtu/dt  (< 0 = muscle absorbs energy while lengthening under load)
  neg_work     = integral of min(power, 0) over the window, J and J/kg
Writes outputs/so_<trial>/muscle_ts.csv.gz (time series, t_ic = time from IC, in_phase = inside that leg's window),
muscle_summary.csv (one row per muscle, its own leg's window) and window.csv (IC + absorption end per leg).
"""
import os
import sys

import numpy as np
import opensim as osim
import pandas as pd
from scipy.signal import medfilt

from animate_landing import OUT, absorption_end, load

trial, sub = sys.argv[1:3]
so = os.path.join(OUT, "so_" + trial)
setup = open(os.path.join(so, "setup_so.xml")).read()
model_file = setup.split("<model_file>")[1].split("<")[0]
q_file = setup.split("<coordinates_file>")[1].split("<")[0]
osim.Logger.setLevelString("error")

gh, g = load(os.path.join(so, trial + "_grf_named.mot"))
fz = g[:, gh.index("r_ground_force_vy")] + g[:, gh.index("l_ground_force_vy")]
ic = g[np.argmax(fz > 20), 0]
fh, frc = load(os.path.join(so, f"{trial}_StaticOptimization_force.sto"))
ah, act = load(os.path.join(so, f"{trial}_StaticOptimization_activation.sto"))
qh, q = load(q_file)
deg = "inDegrees=yes" in open(q_file).read(2000)
ends = absorption_end(os.path.join(OUT, trial + "_ik.mot"), ic)  # per leg
pd.DataFrame([dict(trial=trial, ic=ic, end_r=ends["r"], end_l=ends["l"])]).to_csv(os.path.join(so, "window.csv"), index=False)
w = (frc[:, 0] >= ic - 0.05) & (frc[:, 0] <= max(ends.values()))
t = frc[w, 0]

m = osim.Model(model_file)
for mus in m.getMuscles():
    mus.set_ignore_tendon_compliance(True)  # fiber length from geometry, as in SO
s = m.initSystem()
mass = m.getTotalMass(s)
coords = m.getCoordinateSet()
muscles = [mus.getName() for mus in m.getMuscles()]


def lengths():
    m.realizePosition(s)
    out = []
    for n in muscles:
        mus = m.getMuscles().get(n)
        out.append((mus.getLength(s), mus.getFiberLength(s) / mus.getOptimalFiberLength()))
    return np.array(out)


for i in range(coords.getSize()):
    coords.get(i).setValue(s, 0.0, False)
ref = lengths()[:, 0]
L, LF = [], []
for tt in t:
    for i in range(coords.getSize()):
        c = coords.get(i)
        if c.getName() in qh:
            v = np.interp(tt, q[:, 0], q[:, qh.index(c.getName())])
            c.setValue(s, np.radians(v) if deg and c.getMotionType() == 1 else v, False)  # 1 = rotational
    m.assemble(s)
    x = lengths()
    L.append(x[:, 0])
    LF.append(x[:, 1])
L, LF = np.array(L), np.array(LF)
F = np.column_stack([frc[w, fh.index(n)] for n in muscles])
A = np.column_stack([act[w, ah.index(n)] for n in muscles])
# SO has no activation dynamics: at impact it gives 1-2 frame spikes (sub01 DJ_t1 gasmed_l 0.1 -> 6.1 -> 0.7 BW in 3 ms)
# and Ipopt sometimes fails a frame. Failed frames -> interpolated, then 5-frame (5 ms at 1000 Hz) median.
log = os.path.join(so, "so.log")
bad = np.zeros(len(t), bool)
for x in open(log).read().splitlines() if os.path.exists(log) else []:
    if "could not find a solution" in x:
        bad |= np.isclose(t, float(x.split("time =")[1].split()[0].rstrip(".")), atol=5e-4)
for X in (F, A):
    for j in range(X.shape[1]):
        X[bad, j] = np.interp(t[bad], t[~bad], X[~bad, j])
        X[:, j] = medfilt(X[:, j], 5)
V = np.gradient(L, t, axis=0)
P = -F * V
dt = np.gradient(t)
M = np.column_stack([t <= ends[n[-1]] for n in muscles])  # each muscle: its own leg's absorption phase
S = (L - ref) / ref

ts = pd.DataFrame({
    "trial": trial, "t_ic": np.repeat(t - ic, len(muscles)), "muscle": np.tile(muscles, len(t)),
    "force_bw": (F / (mass * 9.81)).ravel(), "activation": A.ravel(),
    "mtu_strain": S.ravel(), "fiber_strain": (LF - 1).ravel(), "power_w": P.ravel(), "in_phase": M.ravel()})
ts.to_csv(os.path.join(so, "muscle_ts.csv.gz"), index=False)
neg = (np.minimum(P, 0) * dt[:, None] * M).sum(0)
summ = pd.DataFrame({
    "trial": trial, "muscle": muscles, "peak_force_bw": np.where(M, F, -np.inf).max(0) / (mass * 9.81),
    "t_peak_force_ms": (t[np.where(M, F, -np.inf).argmax(0)] - ic) * 1000,
    "peak_mtu_strain": np.where(M, S, -np.inf).max(0), "peak_fiber_strain": np.where(M, LF - 1, -np.inf).max(0),
    "neg_work_j": neg, "neg_work_jkg": neg / mass})
summ.to_csv(os.path.join(so, "muscle_summary.csv"), index=False)
show = summ[summ.muscle.str.match(r"(bflh|bfsh|semiten|semimem|vaslat|recfem|gasmed|soleus)_[rl]$")]
print(f"IC {ic:.3f} s, {len(t)} frames ({int(bad.sum())} failed, interpolated), mass {mass:.1f} kg, rigid tendon")
print(show.drop(columns="trial").round(3).to_string(index=False))
