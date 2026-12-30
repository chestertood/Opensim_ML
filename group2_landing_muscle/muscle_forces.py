"""Leg muscle forces during the first landing of a drop jump: IK + GRF -> Static Optimization.

    python muscle_forces.py s01_DJ_t1 sub01

Needs outputs/<sub>_scaled.osim, <trial>_ik.mot, <trial>_grf.mot (from landing_ik.py).
Writes outputs/so_<trial>/:
  <trial>_grf_named.mot, external_loads.xml, reserves.xml, setup_so.xml   (provenance)
  <trial>_StaticOptimization_activation.sto / _force.sto                  (SO results)
  <trial>_so_states.sto   coordinates + muscle activations -> OpenSim GUI colours muscles by activation
  show_muscles_gui.py     GUI: Scripts > Run... > this file
  muscle_forces.png
Static optimization = minimise sum(activation^2) frame by frame; reserves (opt force 1) cover what muscles can't.
Reserves must stay small vs joint moments (Hicks 2015: < 5% of peak net joint moment) before forces are trusted.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import opensim as osim  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402

from animate_landing import OUT, absorption_end, add_scene, load  # noqa: E402

# ===== parameters to vary for the dataset (1.0 / None = the real subject) =====
TRIAL, SUB = "s01_DJ_t1", "sub01"   # or on the command line: python muscle_forces.py s01_DJ_t1 sub01
STRENGTH = {          # x max isometric force, by muscle-name prefix (weak / fatigued < 1 < trained)
    "vas": 1.0,       # vastus lateralis / medialis / intermedius
    "recfem": 1.0,    # rectus femoris
    "bf": 1.0,        # biceps femoris long + short head
    "semi": 1.0,      # semitendinosus, semimembranosus
    "gas": 1.0,       # gastrocnemius med + lat
    "soleus": 1.0,
}
MASS_KG = None        # body mass in kg; None = real subject. Body masses + GRF scaled to it
                      # (assumes a heavier person lands the same way)
HEIGHT_CM = None      # standing height in cm; None = real subject (sub01 165)
LEG_RATIO = None      # leg length / height (participant_log "Leg length"); None = real (sub01 0.52)
                      # legs (femur..toes) and upper body (pelvis, torso, arms) scaled separately to hit both;
                      # bones, joint centres, muscle attachments + fiber/tendon lengths all scale with them.
                      # Same joint angles are replayed, so feet no longer sit exactly on the measured COP
# ========================================================================

PAD = 0.05            # s before touch-down / after take-off kept in the window
LOWPASS = 15.0        # Hz on coordinates AND GRF; landing impact needs more than the 6 Hz used for walking
RRA_HZ = 1000         # SO frame rate when using rra.py kinematics (RRA output is not filtered again)
# x max isometric force of EVERY muscle, part of the base model (not a what-if). Landing needs more than the generic
# model: at 1.0 sub01 DJ_t1 saturates vasti/soleus 25-45% of the window and leg reserves reach 78 N*m.
FMAX_SCALE = float(os.environ.get("FMAX_SCALE", 2.0))  # 1.5 still saturates vasti 15%; 2.0 none (sensitivity: 1.5, 3)
FZ_MIN = 20.0         # N; below this a plate is "unloaded" -> force and COP zeroed (COP is NaN/noise there)
COP_MIN = 50.0        # N raw vertical force before COP and free moment are trusted
SHOW = ["vaslat_r", "vasmed_r", "recfem_r", "bflh_r", "semiten_r", "gasmed_r", "soleus_r", "glmax2_r"]

LEG_BODIES = ("femur", "tibia", "patella", "talus", "calcn", "toes")


def pelvis_over_heel(m):
    """Pelvis origin height above the right heel with every joint at 0: how far legs+pelvis hold the body up."""
    s = m.initSystem()
    for c in m.getCoordinateSet():
        if not c.getLocked(s) and not c.isDependent(s) and c.getName() != "pelvis_ty":
            c.setValue(s, 0, False)
    m.realizePosition(s)
    b = m.getBodySet()
    return b.get("pelvis").getPositionInGround(s)[1] - b.get("calcn_r").getPositionInGround(s)[1]


trial, sub = sys.argv[1:3] if len(sys.argv) >= 3 else (TRIAL, SUB)
if HEIGHT_CM is not None and not 100 <= HEIGHT_CM <= 230:
    sys.exit(f"HEIGHT_CM = {HEIGHT_CM}: give height in cm, e.g. 175")
model_file = os.path.join(OUT, sub + "_scaled.osim")
ik_file = os.path.join(OUT, trial + "_ik.mot")
rra_dir = os.path.join(OUT, "rra_" + trial)
USE_RRA = os.path.exists(os.path.join(rra_dir, sub + "_rra.osim")) and not os.environ.get("GRF_ONLY")  # rra.py done -> its torso COM + kinematics (GRF step: always IK, a stale rra_ dir must not leak in)
if USE_RRA:
    model_file = os.path.join(rra_dir, sub + "_rra.osim")
    # RRA writes every CMC step (~2300 Hz, uneven); SO solves every frame -> resample to RRA_HZ.
    # 250 Hz lost the impact: pelvis_list residual 106 N*m 11 ms after contact (RRA itself: 10)
    rh, rq = load(os.path.join(rra_dir, trial + "_Kinematics_q.sto"))
    t_new = np.arange(rq[0, 0], rq[-1, 0], 1.0 / RRA_HZ)
    rq = np.column_stack([t_new] + [np.interp(t_new, rq[:, 0], rq[:, j]) for j in range(1, rq.shape[1])])
    ik_file = os.path.join(rra_dir, f"{trial}_rra_q_{RRA_HZ}Hz.mot")
    with open(ik_file, "w") as fh0:
        fh0.write(f"{trial}_rra\nversion=1\nnRows={len(rq)}\nnColumns={len(rh)}\ninDegrees=yes\nendheader\n")
        fh0.write("\t".join(rh) + "\n")
        np.savetxt(fh0, rq, delimiter="\t", fmt="%.8f")
print("kinematics:", "RRA" if USE_RRA else "IK (run rra.py for residual-consistent kinematics)", "| FMAX_SCALE", FMAX_SCALE)
if FMAX_SCALE != 1.0:
    m0 = osim.Model(model_file)
    for mus in m0.getMuscles():
        mus.setMaxIsometricForce(mus.getMaxIsometricForce() * FMAX_SCALE)
    os.makedirs(os.path.join(OUT, "so_" + trial), exist_ok=True)
    model_file = os.path.join(OUT, "so_" + trial, f"{sub}_fmax{FMAX_SCALE:g}.osim")
    m0.printToXML(model_file)
osim.Logger.setLevelString("warn")
log = pd.read_excel(os.path.join(os.path.dirname(OUT), "data_acl_landing", "participant_log.xlsx"), header=1)
row = log[log["participants "].str.strip() == sub].iloc[0]
real_h, real_leg = row["Height (m)"], row["Leg length (cm)"] / 100
m_ = osim.Model(model_file)
real_kg = m_.getTotalMass(m_.initSystem())
MASS_SCALE = MASS_KG / real_kg if MASS_KG else 1.0
h = HEIGHT_CM / 100 if HEIGHT_CM else real_h
leg = (LEG_RATIO or real_leg / real_h) * h
s_leg, s_up = leg / real_leg, (h - leg) / (real_h - real_leg)

changed = {k: v for k, v in STRENGTH.items() if v != 1.0}
for k, v in (("kg", MASS_KG), ("cm", HEIGHT_CM), ("leg", LEG_RATIO)):
    if v:
        changed[k] = v
tag = "".join(f"_{k}{v:g}" for k, v in changed.items())  # each parameter set gets its own folder
SO_DIR = os.path.join(OUT, "so_" + trial + tag)
os.makedirs(SO_DIR, exist_ok=True)
if changed:
    for mus in m_.getMuscles():
        f = next((v for k, v in STRENGTH.items() if mus.getName().startswith(k)), 1.0)
        mus.setMaxIsometricForce(mus.getMaxIsometricForce() * f)
    before = pelvis_over_heel(m_)
    scales = osim.ScaleSet()
    for b in m_.getBodySet():
        k = s_leg if b.getName().startswith(LEG_BODIES) else s_up
        sc = osim.Scale()
        sc.setSegmentName(b.getName())
        sc.setScaleFactors(osim.Vec3(k, k, k))
        sc.setApply(True)
        scales.cloneAndAppend(sc)
    # preserve mass distribution, total = target mass; muscles rescale fiber + tendon slack length with the path
    m_.scale(m_.initSystem(), scales, True, real_kg * MASS_SCALE)
    dy = pelvis_over_heel(m_) - before
    model_file = os.path.join(SO_DIR, sub + "_varied.osim")
    m_.printToXML(model_file)
    if dy:  # same joint angles, longer/shorter legs -> lift/lower the pelvis so feet stay on the floor
        qh0, q0 = load(ik_file)
        q0[:, qh0.index("pelvis_ty")] += dy
        ik_file = os.path.join(SO_DIR, trial + "_ik_varied.mot")
        with open(ik_file, "w") as fh0:
            fh0.write(f"{trial}_ik_varied\nversion=1\nnRows={len(q0)}\nnColumns={len(qh0)}\ninDegrees=yes\nendheader\n")
            fh0.write("\t".join(qh0) + "\n")
            np.savetxt(fh0, q0, delimiter="\t", fmt="%.8f")
    print(f"parameters: {changed} -> height {h:.2f} m, leg {leg:.2f} m (x{s_leg:.3f}), "
          f"upper x{s_up:.3f}, pelvis shift {dy * 100:+.1f} cm")

# --- 1. GRF: rename plate columns to ExternalForce style, zero unloaded plates, pick the foot on each plate
gh, g = load(os.path.join(OUT, trial + "_grf.mot"))
t_g = g[:, 0]
# same low-pass as the coordinates: different cut-offs for GRF and kinematics make false joint-moment spikes at impact
# (dataset paper used 3rd-order zero-lag Butterworth 15 Hz on both)
b_lp, a_lp = butter(3, LOWPASS / (0.5 / np.median(np.diff(t_g))))
plates = {}
for p in ("1", "2"):
    f = filtfilt(b_lp, a_lp, np.nan_to_num(g[:, [gh.index(f"f{p}_{k}") for k in "123"]]), axis=0)
    # COP and free moment (= M - COP x F) are garbage while the RAW force is small (sub02 DJ_f_t1: COP -7.2 m, moment
    # 3.9e6 N*m), but the filtered force rises a few ms before the raw one. COP: taken where raw Fz > COP_MIN, held /
    # interpolated elsewhere; moment: zeroed there BEFORE filtering. Without this: 108 N*m yaw residual at IC.
    loaded = np.nan_to_num(g[:, gh.index(f"f{p}_2")]) > COP_MIN
    cop = g[:, [gh.index(f"p{p}_{k}") for k in "123"]]
    if loaded.any():
        cop = np.column_stack([np.interp(t_g, t_g[loaded], cop[loaded, k]) for k in range(3)])
    mom = filtfilt(b_lp, a_lp, np.where(loaded[:, None], np.nan_to_num(g[:, [gh.index(f"m{p}_{k}") for k in "123"]]), 0), axis=0)
    off = ~(f[:, 1] > FZ_MIN)
    f[off], cop[off], mom[off] = 0, 0, 0
    f, mom = f * MASS_SCALE, mom * MASS_SCALE
    plates[p] = (f, np.nan_to_num(cop), np.nan_to_num(mom))
fz = plates["1"][0][:, 1] + plates["2"][0][:, 1]
on = t_g[np.argmax(fz > FZ_MIN)]
air = (t_g > on + 0.05) & (fz < FZ_MIN)  # +50 ms: skip touch-down flicker
off_t = t_g[np.argmax(air)] if air.any() else min(on + 0.4, t_g[-1] - PAD)  # SLH: stick landing, no take-off
# SO only up to the end of absorption (peak knee flexion, later leg): push-off is not analysed (rigid tendon,
# see animate_landing.absorption_end) and is ~half the SO time. Always from IK: the window is the same with RRA.
a_end = max(absorption_end(os.path.join(OUT, trial + "_ik.mot"), on).values())
t0, t1 = on - PAD, min(off_t, a_end) + PAD

model = osim.Model(model_file)
state = model.initSystem()
qh, q = load(ik_file)
# peak of the FIRST landing only: the second landing is often higher but outside the cropped IK / RRA window
pk = np.argmax(np.where((t_g >= on) & (t_g <= a_end), fz, -1))
k_peak = np.argmin(abs(q[:, 0] - t_g[pk]))
for c in model.getCoordinateSet():
    if c.getName() in qh and not c.getLocked(state) and not c.isDependent(state):
        v = q[k_peak, qh.index(c.getName())]
        c.setValue(state, np.radians(v) if c.getMotionType() == 1 else v, False)
model.assemble(state)
heel = {s: model.getBodySet().get("calcn_" + s).getPositionInGround(state).to_numpy() for s in "rl"}
side = {}
for p in ("1", "2"):
    if plates[p][0][:, 1].max() > 0:  # unloaded plate (SLH) has no COP: it gets the other foot below
        side[p] = min("rl", key=lambda s: np.hypot(*(heel[s] - plates[p][1][pk])[[0, 2]]))
for p in ("1", "2"):
    if p not in side:
        side[p] = ({"r", "l"} - set(side.values())).pop()
assert set(side.values()) == {"r", "l"}, f"both plates mapped to the same foot: {side}"
print(f"first landing {on:.2f}-{off_t:.2f} s, plate1 -> {side['1']} foot, plate2 -> {side['2']} foot")

cols, data = ["time"], [t_g]
for p, s in side.items():
    f, cop, mom = plates[p]
    for name, arr in ((f"{s}_ground_force_v", f), (f"{s}_ground_force_p", cop), (f"{s}_ground_torque_", mom)):
        cols += [name + a for a in "xyz"]
        data += [arr[:, 0], arr[:, 1], arr[:, 2]]
grf_file = os.path.join(SO_DIR, trial + "_grf_named.mot")
with open(grf_file, "w") as fh:
    fh.write(f"{trial}_grf\nversion=1\nnRows={len(t_g)}\nnColumns={len(cols)}\ninDegrees=no\nendheader\n")
    fh.write("\t".join(cols) + "\n")
    np.savetxt(fh, np.column_stack(data), delimiter="\t", fmt="%.6f")

loads = "".join(f"""
    <ExternalForce name="{s}_grf">
      <applied_to_body>calcn_{s}</applied_to_body>
      <force_expressed_in_body>ground</force_expressed_in_body>
      <point_expressed_in_body>ground</point_expressed_in_body>
      <force_identifier>{s}_ground_force_v</force_identifier>
      <point_identifier>{s}_ground_force_p</point_identifier>
      <torque_identifier>{s}_ground_torque_</torque_identifier>
    </ExternalForce>""" for s in "rl")
open(os.path.join(SO_DIR, "external_loads.xml"), "w").write(
    f'<?xml version="1.0" encoding="UTF-8"?>\n<OpenSimDocument Version="40000">\n<ExternalLoads name="grf">\n'
    f"  <objects>{loads}\n  </objects>\n  <datafile>{os.path.basename(grf_file)}</datafile>\n"
    f"</ExternalLoads>\n</OpenSimDocument>\n")
if os.environ.get("GRF_ONLY"):  # batch.py: rra.py needs only the GRF files
    sys.exit()

# --- 2. reserves: pelvis residuals + leg joints (model already has lumbar/arm actuators, no muscles there)
have = {osim.CoordinateActuator.safeDownCast(a).get_coordinate()
        for a in model.getForceSet() if a.getConcreteClassName() == "CoordinateActuator"}
acts = []
for c in model.getCoordinateSet():
    n = c.getName()
    if n in have or c.getLocked(state) or c.isDependent(state):
        continue
    # knee add/rot: ligaments + bone carry these, muscles barely act -> strong "passive" actuator, not a reserve
    # pelvis residuals: model/GRF mismatch lands here; weak residuals made Ipopt fail on ~half the frames
    opt = 100.0 if ("knee_add" in n or "knee_rot" in n or n.startswith("pelvis")) else 1.0
    acts.append(f'<CoordinateActuator name="reserve_{n}"><coordinate>{n}</coordinate>'
                f"<optimal_force>{opt}</optimal_force><min_control>-Inf</min_control>"
                f"<max_control>Inf</max_control></CoordinateActuator>")
open(os.path.join(SO_DIR, "reserves.xml"), "w").write(
    '<?xml version="1.0" encoding="UTF-8"?>\n<OpenSimDocument Version="40000">\n<ForceSet name="reserves">\n'
    "<objects>\n" + "\n".join(acts) + "\n</objects>\n</ForceSet>\n</OpenSimDocument>\n")

# --- 3. Static Optimization via AnalyzeTool (setup file kept as the provenance record)
setup = os.path.join(SO_DIR, "setup_so.xml")
open(setup, "w").write(f"""<?xml version="1.0" encoding="UTF-8"?>
<OpenSimDocument Version="40000">
<AnalyzeTool name="{trial}">
  <model_file>{model_file}</model_file>
  <replace_force_set>false</replace_force_set>
  <force_set_files>reserves.xml</force_set_files>
  <results_directory>.</results_directory>
  <initial_time>{t0:.4f}</initial_time>
  <final_time>{t1:.4f}</final_time>
  <solve_for_equilibrium_for_auxiliary_states>true</solve_for_equilibrium_for_auxiliary_states>
  <AnalysisSet name="Analyses"><objects>
    <StaticOptimization name="StaticOptimization">
      <on>true</on><start_time>{t0:.4f}</start_time><end_time>{t1:.4f}</end_time><step_interval>1</step_interval>
      <in_degrees>true</in_degrees><use_model_force_set>true</use_model_force_set>
      <activation_exponent>2</activation_exponent><use_muscle_physiology>true</use_muscle_physiology>
      <optimizer_convergence_criterion>0.0001</optimizer_convergence_criterion>
      <optimizer_max_iterations>1000</optimizer_max_iterations>
    </StaticOptimization>
  </objects></AnalysisSet>
  <external_loads_file>external_loads.xml</external_loads_file>
  <coordinates_file>{ik_file}</coordinates_file>
  <lowpass_cutoff_frequency_for_coordinates>{-1 if USE_RRA else LOWPASS}</lowpass_cutoff_frequency_for_coordinates>
</AnalyzeTool>
</OpenSimDocument>
""")
cwd = os.getcwd()
os.chdir(SO_DIR)  # force_set_files / external loads resolve relative to here
try:
    osim.Logger.removeFileSink()
    if os.path.exists("so.log"):
        os.remove("so.log")
    osim.Logger.addFileSink("so.log")  # so_qc.py reads optimizer failures ("could not find a solution at time")
    osim.AnalyzeTool(setup, True).run()
    osim.Logger.removeFileSink()
finally:
    os.chdir(cwd)

# --- 4. results: forces, reserves, GUI states file
ah, act = load(os.path.join(SO_DIR, f"{trial}_StaticOptimization_activation.sto"))
fh_, frc = load(os.path.join(SO_DIR, f"{trial}_StaticOptimization_force.sto"))
t = frc[:, 0]
muscles = [m.getName() for m in model.getMuscles()]
bw = model.getTotalMass(state) * 9.81
print(f"\n{'muscle':10s} peak force (N)  x BW   at t (s)  peak activation")
for m in SHOW:
    j = fh_.index(m)
    k = frc[:, j].argmax()
    print(f"{m:10s} {frc[k, j]:10.0f}  {frc[k, j] / bw:6.2f}   {t[k]:.3f}     {act[:, ah.index(m)].max():.2f}")
print("\nlargest |reserve| (N*m or N; pelvis_* = residuals):")
res = sorted(((abs(frc[:, j]).max(), n) for j, n in enumerate(fh_) if n.startswith("reserve_")), reverse=True)
for v, n in res[:6]:
    print(f"  {n:28s} {v:8.1f}")

# states for the GUI: coordinates (rad/m, state paths) + activations in the SO window
coords = {c.getName(): c for c in model.getCoordinateSet()}
rows = [(np.abs(q[:, 0] - tt)).argmin() for tt in t]
labels, cols_ = [], []
for n, c in coords.items():
    if n not in qh:
        continue
    v = q[rows, qh.index(n)]
    labels.append(c.getAbsolutePathString() + "/value")
    cols_.append(np.radians(v) if c.getMotionType() != 2 else v)
for m in muscles:
    labels.append(f"/forceset/{m}/activation")
    cols_.append(act[:, ah.index(m)])
states_file = os.path.join(SO_DIR, f"{trial}_so_states.sto")
with open(states_file, "w") as fh2:
    fh2.write(f"{trial}_so_states\nversion=1\nnRows={len(t)}\nnColumns={len(labels) + 1}\ninDegrees=no\nendheader\n")
    fh2.write("time\t" + "\t".join(labels) + "\n")
    np.savetxt(fh2, np.column_stack([t] + cols_), delimiter="\t", fmt="%.6f")
view_file = os.path.join(SO_DIR, sub + "_view.osim")  # same model + road and box, for looking at only
add_scene(model_file, ik_file, view_file)
open(os.path.join(SO_DIR, "show_muscles_gui.py"), "w").write(
    "# OpenSim GUI: Scripts > Run... > this file. Muscles turn red with activation.\nimport os\n"
    f'here = r"{SO_DIR}"\nloadModel(r"{view_file}")\n'
    f'loadMotion(os.path.join(here, "{os.path.basename(states_file)}"))\n')

fig, ax = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
ax[0].plot(t_g, fz / bw)
ax[0].set_xlim(t0, t1)
ax[0].set_ylabel("vertical GRF (x BW)")
for m in SHOW:
    ax[1].plot(t, frc[:, fh_.index(m)] / bw, label=m)
ax[1].set_ylabel("muscle force (x BW)")
ax[1].set_xlabel("time (s)")
ax[1].legend(ncol=2, fontsize=8)
fig.suptitle(f"{trial}: right-leg muscle forces, static optimization")
plt.tight_layout()
fig.savefig(os.path.join(SO_DIR, "muscle_forces.png"), dpi=110)
print("\nsaved", SO_DIR)
