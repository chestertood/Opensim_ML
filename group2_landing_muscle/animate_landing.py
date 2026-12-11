"""Side-view stick figure of an IK result + vertical GRF -> outputs/<trial>.gif (no OpenSim GUI needed).

    python animate_landing.py s01_CMJ_t1 sub01
    python animate_landing.py s01_DJ_t1 sub01 1.7 3.4     # only 1.7-3.4 s (step-off -> landing -> jump)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import opensim as osim  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
FPS, STEP = 25, 4  # every 4th IK frame (250 Hz) -> 62.5 Hz shown at 25 fps = 2.5x slow motion
osim.Logger.setLevelString("warn")
# head-torso-pelvis, then each leg hip-knee-ankle-toe: (body, point in body frame)
CHAIN = [("torso", (0, 0.55, 0)), ("torso", (0, 0, 0)), ("pelvis", (0, 0, 0))]
LEG = [("femur_{s}", (0, 0, 0)), ("tibia_{s}", (0, 0, 0)), ("talus_{s}", (0, 0, 0)), ("toes_{s}", (0.05, 0, 0))]


def load(fn):
    lines = open(fn).read().replace("-nan(ind)", "nan").splitlines()  # COP is NaN while airborne
    k = lines.index("endheader")
    return lines[k + 1].split("\t"), np.loadtxt(lines[k + 2:])


ABSORB_MAX = 0.25  # s after IC: cap on the absorption phase (DJ peak knee flexion is ~100-150 ms)


def absorption_end(q_file, ic, sides="rl"):
    """End of the landing absorption phase = time of peak knee flexion after IC, per leg -> {side: time s}.
    Outcomes, QC and the DL dataset stop here: in push-off SO's rigid tendon makes fast-shortening plantarflexors
    drop to 0 N (sub01 DJ_f_t2: soleus fiber at 1.7x max shortening velocity) and reserves take over."""
    h, q = load(q_file)
    w = (q[:, 0] > ic) & (q[:, 0] <= ic + ABSORB_MAX)
    return {s: q[w, 0][np.argmax(q[w, h.index(f"knee_angle_{s}")])] for s in sides}


LIFT = 0.20  # m; view model only: road is a slab 0..LIFT and the body rides LIFT higher (ground_pelvis offset),
             # so the road top is not coplanar with the GUI's own floor at y=0 (that flickered)


def add_scene(model_file, ik_file, out_file):
    """Copy of the model standing on a road slab with grass around it and the box under the start pose.
    Box height = lowest foot point in the first frame (sub01: 0.34 m vs 0.30 m in the protocol).
    Visual geometry only (no contact, no mass) + the whole body lifted by LIFT: analysis results unchanged,
    the same motion/states files play on it. For the OpenSim GUI."""
    model = osim.Model(model_file)
    state = model.initSystem()
    head, q = load(ik_file)
    for c in model.getCoordinateSet():
        if c.getName() in head and not c.getLocked(state) and not c.isDependent(state):
            v = q[0, head.index(c.getName())]
            c.setValue(state, np.radians(v) if c.getMotionType() == 1 else v, False)
    model.assemble(state)
    heel = np.mean([model.getBodySet().get("calcn_" + s).getPositionInGround(state).to_numpy() for s in "rl"], 0)
    box_h = min(model.getBodySet().get(b + s).getPositionInGround(state)[1] for b in ("calcn_", "toes_") for s in "rl")
    x0, z0 = heel[0], heel[2] + 0.10  # box centre under the feet (subject faces +z, feet reach ~20 cm past heel)

    def brick(name, half, centre, rgb):
        frame = osim.PhysicalOffsetFrame(name, model.getGround(), osim.Transform(osim.Vec3(*centre)))
        b = osim.Brick(osim.Vec3(*half))
        b.setColor(osim.Vec3(*rgb))
        frame.attachGeometry(b)
        model.addComponent(frame)

    zc = z0 + 2.0                       # road runs along the jump direction, box sits on it
    top = LIFT                          # road surface = the force-plate floor of the data
    brick("grass", (12, (top - 0.03) / 2, 12), (x0, (top - 0.03) / 2, zc), (0.35, 0.55, 0.3))   # 3 cm below road
    brick("road", (2.5, top / 2, 6.0), (x0, top / 2, zc), (0.25, 0.25, 0.27))                     # asphalt slab
    for i, x in enumerate((x0 - 2.3, x0 + 2.3)):                                                  # white edge lines
        brick(f"road_edge{i}", (0.06, 0.002, 6.0), (x, top + 0.002, zc), (0.95, 0.95, 0.95))
    for i in range(12):                                                                           # dashed centre
        brick(f"road_dash{i}", (0.05, 0.002, 0.25), (x0 + 1.2, top + 0.002, zc - 5.5 + i), (0.95, 0.85, 0.2))
    brick("box", (0.30, box_h / 2, 0.25), (x0, top + box_h / 2, z0), (0.6, 0.45, 0.3))           # wooden box
    for j in model.getJointSet():       # lift the body onto the road surface
        if j.getChildFrame().findBaseFrame().getName() == "pelvis":
            j.upd_frames(0).set_translation(osim.Vec3(0, LIFT, 0))
    model.finalizeConnections()
    model.printToXML(out_file)


def main(trial, sub, t_from=None, t_to=None):
    model = osim.Model(os.path.join(OUT, sub + "_scaled.osim"))
    state = model.initSystem()
    head, q = load(os.path.join(OUT, trial + "_ik.mot"))
    coords = [(head.index(c.getName()), c) for c in model.getCoordinateSet() if c.getName() in head]
    gh, g = load(os.path.join(OUT, trial + "_grf.mot"))
    fz = g[:, gh.index("f1_2")] + g[:, gh.index("f2_2")]  # y is up after rotation
    bw = model.getTotalMass(state) * 9.81
    bodies = model.getBodySet()

    def pts(row):
        for i, c in coords:
            v = row[i]
            c.setValue(state, np.radians(v) if c.getMotionType() == 1 else v, False)
        model.realizePosition(state)
        p = lambda b, x: [bodies.get(b).findStationLocationInGround(state, osim.Vec3(*x)).get(k) for k in (2, 1)]  # side view: lab x is left-right
        return [np.array([p(b, x) for b, x in CHAIN] + [p(b.format(s=s), x) for b, x in LEG]) for s in "rl"]

    t0 = float(t_from) if t_from else q[0, 0]
    t1 = float(t_to) if t_to else q[-1, 0]
    rows = [i for i in range(0, len(q), STEP) if t0 <= q[i, 0] <= t1]
    frames = [pts(q[i]) for i in rows]
    times = q[list(rows), 0]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})
    lines = [ax.plot([], [], "-o", lw=4, ms=4, color=c)[0] for c in ("tab:red", "tab:blue")]
    ax.axhline(0, color="0.4")
    ax.set_aspect("equal")
    allx = np.concatenate([f[0][:, 0] for f in frames])
    ax.set_xlim(allx.min() - 0.5, allx.max() + 0.5)
    ax.set_ylim(-0.1, 2.0)
    ax.set_title(f"{trial}  (red = right leg)")
    ax2.plot(g[:, 0], fz / bw)
    ax2.set_xlim(t0, t1)
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("vertical GRF (x body weight)")
    cursor = ax2.axvline(times[0], color="r")
    plt.tight_layout()

    def draw(k):
        for ln, leg in zip(lines, frames[k]):
            ln.set_data(leg[[0, 1, 2, 3, 4, 5, 6], 0], leg[[0, 1, 2, 3, 4, 5, 6], 1])
        cursor.set_xdata([times[k]])
        return [*lines, cursor]

    path = os.path.join(OUT, trial + ".gif")
    FuncAnimation(fig, draw, frames=len(frames)).save(path, writer=PillowWriter(fps=FPS))
    print("saved", path)


if __name__ == "__main__":
    main(*sys.argv[1:5])
