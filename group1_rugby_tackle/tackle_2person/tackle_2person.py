"""Rugby-style tackle between two people (planar, multi-segment rag-doll), forward dynamics in OpenSim.

Each person = trunk, head, thigh, shank, foot, upper arm, forearm+hand (left/right lumped: planar model).
Sizes from height (Drillis & Contini / Winter 2009 ratios), masses from body mass (de Leva 1996 fractions,
both sides summed). Every joint = passive spring-damper (stand-in for muscle tone, NOT muscles) + knee/elbow
range limits. Body-body and body-ground contact = Hunt-Crossley spheres.
Tackler (p1) runs at +x, ball carrier (p2) runs at -x. Physics starts at contact; the run-up in the
.sto is a constant-speed slide added for viewing (see write_with_approach).

Out (outputs/): tackle.osim + tackle_states.sto (GUI: File > Open Model, then File > Load Motion), tackle.png
Prints per person: speed change, peak head/trunk acceleration, HIC15, peak joint loads, fell or not.
Run:  python tackle_2person.py
"""
import os
import sys

import numpy as np
import opensim as osim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "0_common", "3_python"))  # hic() lives in the lesson folder
from example_drop_test import hic

osim.Logger.setLevelString("warn")

# ---- people and scenario (knobs) ----
PEOPLE = [  # name, height (m), mass (kg), run speed (m/s, + = toward +x), trunk lean (deg), arms forward (deg)
    ("p1", 1.60, 60.0, 4.0, 30.0, 70.0),   # tackler: leans in, arms reaching
    ("p2", 1.90, 80.0, -3.0, 5.0, 20.0),   # ball carrier: nearly upright, arms holding ball
]
GAP = 0.02            # m between closest spheres at t=0 (physics start)
DURATION = 6.0        # s of real dynamics from first contact on (collision + aftermath)
APPROACH = 4.0        # s of run-up shown before contact in the .sto (constant speed, visual only)
COLLISION = 0.3       # s after contact counted as "the hit" (later peaks = falling to the ground)
DT = 0.0005           # s output sampling
ACCURACY = 1e-5       # integrator accuracy (1e-4 is faster, see tackle_dataset.py check)
# joint spring-dampers: K Nm/rad, C Nm*s/rad, for a 70 kg person (scaled by mass). Assumed "muscle tone", tune.
JOINT_KC = {"hip": (800, 50), "knee": (800, 40), "ankle": (600, 30), "shoulder": (60, 5), "elbow": (20, 2), "neck": (60, 2)}
BODY_K, BODY_C = 2e5, 0.3      # body-body contact stiffness / dissipation (soft tissue), NOT calibrated
#   sweep (0.3 s): K 2e5/C .3 -> 15 kN, 1e6/.3 -> 25 kN, 3e6/.2 -> 33 kN; C=1 gave 118 kN (damping blows up at 7 m/s)
GROUND_K, GROUND_C, MU = 1e7, 1.0, 0.6
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

# segment: (mass fraction, length / height). de Leva 1996 male, left+right summed; sum of mass = 1.
SEG = {"upper": (0.4346, 0.340), "head": (0.0694, 0.130), "thigh": (0.2832, 0.245), "shank": (0.0866, 0.246),
       "foot": (0.0274, 0.152), "uarm": (0.0542, 0.186), "farm": (0.0446, 0.254)}
ANKLE_H, SHOULDER_H = 0.039, 0.288   # ankle height, shoulder above hip, / height
CONTACT = ("chest", "belly", "shoulder", "headball", "hand", "knee")   # spheres that hit the other person / floor


def rod_inertia(m, length):
    i = m * length**2 / 12
    return osim.Inertia(i, max(i * 0.2, 1e-3), i)


def add_person(model, name, H, mass, facing, color):
    """facing = +1 (looks toward +x) or -1. Body origins sit at the proximal joint."""
    L = {s: f * H for s, (_, f) in SEG.items()}
    b = {}
    for s, (mf, _) in SEG.items():
        up = 1 if s in ("upper", "head") else -1           # trunk/head extend up from origin, limbs down
        com = osim.Vec3(0.3 * L["foot"] * facing, -ANKLE_H * H / 2, 0) if s == "foot" else osim.Vec3(0, up * 0.45 * L[s], 0)
        b[s] = osim.Body(f"{name}_{s}", mf * mass, com, rod_inertia(mf * mass, L[s]))
        model.addBody(b[s])

    joints = [osim.PlanarJoint(f"{name}_base", model.getGround(), osim.Vec3(0), osim.Vec3(0), b["upper"], osim.Vec3(0), osim.Vec3(0))]
    for j, parent, child, y in (("hip", "upper", "thigh", 0), ("knee", "thigh", "shank", -L["thigh"]),
                                ("ankle", "shank", "foot", -L["shank"]), ("shoulder", "upper", "uarm", SHOULDER_H * H),
                                ("elbow", "uarm", "farm", -L["uarm"]), ("neck", "upper", "head", L["upper"])):
        pj = osim.PinJoint(f"{name}_{j}", b[parent], osim.Vec3(0, y, 0), osim.Vec3(0), b[child], osim.Vec3(0), osim.Vec3(0))
        pj.updCoordinate().setName(f"{name}_{j}")
        joints.append(pj)
    for j in joints:
        model.addJoint(j)
    for i, c in enumerate(("rz", "tx", "ty")):
        joints[0].upd_coordinates(i).setName(f"{name}_{c}")

    ah, fl, r_foot = ANKLE_H * H, L["foot"], 0.04
    geoms = {  # name: (body, centre, radius)
        "heel": ("foot", (-0.2 * fl * facing, -ah + r_foot, 0), r_foot),
        "toe": ("foot", (0.75 * fl * facing, -ah + r_foot, 0), r_foot),
        "chest": ("upper", (0.04 * facing, 0.70 * L["upper"], 0), 0.15),
        "belly": ("upper", (0.04 * facing, 0.30 * L["upper"], 0), 0.15),
        "shoulder": ("upper", (0.06 * facing, SHOULDER_H * H, 0), 0.10),
        "headball": ("head", (0, 0.5 * L["head"], 0), 0.10),
        "hand": ("farm", (0, -L["farm"], 0), 0.05),
        "knee": ("thigh", (0.03 * facing, -L["thigh"], 0), 0.06),
    }
    for g, (body, c, r) in geoms.items():
        model.addContactGeometry(osim.ContactSphere(r, osim.Vec3(*c), b[body], f"{name}_{g}"))

    # GUI-only shapes (no effect on dynamics)
    shapes = {"upper": osim.Ellipsoid(0.12, L["upper"] / 2, 0.18), "thigh": osim.Cylinder(0.07, L["thigh"] / 2),
              "shank": osim.Cylinder(0.05, L["shank"] / 2), "uarm": osim.Cylinder(0.04, L["uarm"] / 2),
              "farm": osim.Cylinder(0.035, L["farm"] / 2), "foot": osim.Brick(osim.Vec3(fl / 2, ah / 2, 0.05))}
    for s, shape in shapes.items():
        y = L[s] / 2 if s == "upper" else -L[s] / 2
        pos = osim.Vec3(0.3 * fl * facing, -ah / 2, 0) if s == "foot" else osim.Vec3(0, y, 0)
        frame = osim.PhysicalOffsetFrame(f"{name}_{s}_viz", b[s], osim.Transform(pos))
        b[s].addComponent(frame)
        shape.setColor(color)
        frame.attachGeometry(shape)


def contact_force(name, geoms, k, c, mu):
    f = osim.HuntCrossleyForce()
    f.setName(name)
    for g in geoms:
        f.addGeometry(g)
    f.setStiffness(k)
    f.setDissipation(c)
    f.setStaticFriction(mu)
    f.setDynamicFriction(mu * 0.8)
    f.setViscousFriction(0)
    return f


def spring(coord, k, c, rest):
    s = osim.SpringGeneralizedForce(coord)
    s.setName(f"{coord}_spring")
    s.setStiffness(k)
    s.setViscosity(c)
    s.setRestLength(rest)
    return s


def posture(lean, arms, facing):
    """Start angles (rad). Positive z-rotation = counter-clockwise; facing flips forward/back."""
    d = {"rz": -lean, "hip": lean, "knee": -10, "ankle": 10, "shoulder": arms + 0.5 * lean, "elbow": 30, "neck": lean / 2}
    return {k: np.radians(v * facing) for k, v in d.items()}


def build():
    model = osim.Model()
    model.setName("rugby_tackle")
    model.setGravity(osim.Vec3(0, -9.81, 0))
    model.addContactGeometry(osim.ContactHalfSpace(osim.Vec3(0), osim.Vec3(0, 0, -np.pi / 2), model.getGround(), "floor"))

    setup = []
    for (name, H, mass, v, lean, arms), facing, color in zip(PEOPLE, (1, -1), (osim.Vec3(0.2, 0.4, 0.9), osim.Vec3(0.9, 0.3, 0.2))):
        add_person(model, name, H, mass, facing, color)
        q0 = posture(lean, arms, facing)
        for j, (k, c) in JOINT_KC.items():
            model.addForce(spring(f"{name}_{j}", k * mass / 70, c * mass / 70, q0[j]))
        # knee only bends backward, elbow only forward (stiff wall 5 deg past straight); degrees, Nm/deg
        for j, lo, hi in (("knee", -150, 0), ("elbow", 0, 150)):
            lo, hi = sorted((lo * facing, hi * facing))
            model.addForce(osim.CoordinateLimitForce(f"{name}_{j}", hi, 50, lo, 50, 0.5, 5))
        setup.append((name, v, facing, q0))
    names = [s[0] for s in setup]

    feet = [f"{n}_{p}" for n in names for p in ("heel", "toe")]
    model.addForce(contact_force("ground", ["floor"] + feet, GROUND_K, GROUND_C, MU))
    for g in [f"{n}_{p}" for n in names for p in CONTACT]:  # one force per sphere so it only pairs with the floor
        model.addForce(contact_force(f"ground_{g}", ["floor", g], GROUND_K, GROUND_C, MU))
    # ponytail: one force set over both people, so a person's own hand/knee can also push its own trunk (internal, small)
    model.addForce(contact_force("body", [f"{n}_{p}" for n in names for p in CONTACT], BODY_K, BODY_C, 0.3))
    model.finalizeConnections()

    state = model.initSystem()
    cs = model.getCoordinateSet()
    for name, v, facing, q0 in setup:
        for j, q in q0.items():
            cs.get(f"{name}_{j}").setValue(state, q, False)
        cs.get(f"{name}_tx").setSpeedValue(state, v)
        # stand on the floor: lift until the lowest foot sphere just touches y = 0
        model.realizePosition(state)
        low = min(sphere(model, state, f"{name}_{p}")[1] - sphere(model, state, f"{name}_{p}")[2] for p in ("heel", "toe"))
        cs.get(f"{name}_ty").setValue(state, -low, False)
    place_carrier(model, state, *names)
    model.realizePosition(state)
    return model, state, setup


def sphere(model, state, geom):
    g = osim.ContactSphere.safeDownCast(model.getContactGeometrySet().get(geom))
    c = g.getFrame().findStationLocationInGround(state, g.get_location())
    return c.get(0), c.get(1), g.getRadius()


def place_carrier(model, state, n1, n2):
    """Shift the carrier along x so the closest pair of contact spheres is exactly GAP apart."""
    tx = model.getCoordinateSet().get(f"{n2}_tx")
    model.realizePosition(state)
    need = -np.inf
    for p1 in CONTACT:
        x1, y1, r1 = sphere(model, state, f"{n1}_{p1}")
        for p2 in CONTACT:
            x2, y2, r2 = sphere(model, state, f"{n2}_{p2}")
            reach = r1 + r2 + GAP
            if abs(y2 - y1) < reach:
                need = max(need, x1 + np.sqrt(reach**2 - (y2 - y1) ** 2) - (x2 - tx.getValue(state)))
    tx.setValue(state, need, False)


def write_with_approach(sim, names, speeds):
    """GUI file = APPROACH s of constant-speed run-up + the simulated contact/aftermath.
    ponytail: run-up is kinematic (people slide in their start posture, no stepping); the physics starts at
    contact, which is the same as arriving at constant speed. Real strides need prescribed running kinematics."""
    labels = list(sim.getColumnLabels())
    out = osim.TimeSeriesTable()
    out.setColumnLabels(sim.getColumnLabels())
    out.addTableMetaDataString("inDegrees", "no")
    first = sim.getRowAtIndex(0)
    tx = {labels.index(f"/jointset/{n}_base/{n}_tx/value"): v for n, v in zip(names, speeds)}
    for t in np.arange(0, APPROACH, 0.01):
        row = osim.RowVector(first)
        for i, v in tx.items():
            row[i] = first[i] + v * (t - APPROACH)
        out.appendRow(t, row)
    times = sim.getIndependentColumn()
    for k in range(sim.getNumRows()):
        out.appendRow(APPROACH + times[k], sim.getRowAtIndex(k))
    osim.STOFileAdapter.write(out, os.path.join(OUT, "tackle_states.sto"))


JOINTS = ("neck", "shoulder", "elbow", "hip", "knee", "ankle")


def run(save=True):
    model, state, setup = build()
    if save:
        os.makedirs(OUT, exist_ok=True)
        model.printToXML(os.path.join(OUT, "tackle.osim"))

    manager = osim.Manager(model)
    manager.setIntegratorAccuracy(ACCURACY)
    manager.setIntegratorMaximumStepSize(1e-3)
    state.setTime(0)
    manager.initialize(state)

    names = [s[0] for s in setup]
    body_f = model.getForceSet().get("body")
    lab = body_f.getRecordLabels()
    labels = [lab.get(i) for i in range(lab.getSize())]
    p1_cols = [i for i, lab in enumerate(labels) if lab.split(".")[1].startswith(names[0]) and ".force." in lab]
    bodies = {f"{n}_{s}": model.getBodySet().get(f"{n}_{s}") for n in names for s in ("upper", "head")}
    joints = {f"{n}_{j}": model.getJointSet().get(f"{n}_{j}") for n in names for j in JOINTS}
    cs = model.getCoordinateSet()

    t_all, F = [], []
    acc, jload = {k: [] for k in bodies}, {k: [] for k in joints}
    rec = {k: [] for k in ("vx", "ang", "ty")}
    for t in np.arange(0, DURATION + DT / 2, DT):
        if t > 0:
            state = manager.integrate(t)
        model.realizeAcceleration(state)
        vals = body_f.getRecordValues(state)
        F.append(np.hypot(sum(vals.get(i) for i in p1_cols[0::3]), sum(vals.get(i) for i in p1_cols[1::3])))
        for k, b in bodies.items():
            a = b.getLinearAccelerationInGround(state)
            acc[k].append(np.hypot(a.get(0), a.get(1)))  # kinematic acceleration (gravity not included)
        for k, j in joints.items():
            f = j.calcReactionOnChildExpressedInGround(state).get(1)
            jload[k].append(np.hypot(f.get(0), f.get(1)))
        rec["vx"].append([cs.get(f"{n}_tx").getSpeedValue(state) for n in names])
        rec["ty"].append([cs.get(f"{n}_ty").getValue(state) for n in names])
        rec["ang"].append([np.degrees(cs.get(f"{n}_rz").getValue(state)) for n in names])
        t_all.append(t)
    if save:
        write_with_approach(manager.getStatesTable(), names, [s[1] for s in setup])
    arr = lambda d: {k: np.array(v) for k, v in d.items()}  # noqa: E731
    return model, setup, np.array(t_all), np.array(F), {k: v / 9.81 for k, v in arr(acc).items()}, arr(jload), arr(rec)


def main():
    model, setup, t, F, acc_g, jload, rec = run()
    names = [s[0] for s in setup]
    for n, H, m, *_ in PEOPLE:
        total = sum(model.getBodySet().get(f"{n}_{s}").getMass() for s in SEG)
        assert abs(total - m) < 1e-6, (n, total, m)  # segment fractions sum to the body mass
    assert F.max() > 0, "no body-body contact: check GAP / sphere placement"

    hit = t <= COLLISION
    print(f"Peak contact force {F.max() / 1000:.1f} kN (first {COLLISION:.1f} s = the hit; later = falling)")
    for i, (n, H, m, *_) in enumerate(PEOPLE):
        role = "tackler" if i == 0 else "carrier"
        fell = abs(rec["ang"][-1][i]) > 45 or rec["ty"][-1][i] < 0.6 * rec["ty"][0][i]
        head, trunk = acc_g[f"{n}_head"], acc_g[f"{n}_upper"]
        print(f"\n{n} ({role}, {H:.2f} m, {m:.0f} kg): speed {rec['vx'][0][i]:+.2f} -> {rec['vx'][-1][i]:+.2f} m/s, "
              f"{'FELL' if fell else 'stayed up'} (trunk {rec['ang'][-1][i]:+.0f} deg at {DURATION:.0f} s)")
        print(f"  head  : hit {head[hit].max():5.1f} g, HIC15 {hic(t[hit], head[hit]):6.1f} | whole incl. fall {head.max():5.1f} g, HIC15 {hic(t, head):6.1f}")
        print(f"  trunk : hit {trunk[hit].max():5.1f} g | whole {trunk.max():5.1f} g")
        bw = m * 9.81
        print("  joint load (x body weight), hit / whole: " +
              ", ".join(f"{j} {jload[f'{n}_{j}'][hit].max() / bw:.1f}/{jload[f'{n}_{j}'].max() / bw:.1f}" for j in JOINTS))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(7, 8))
    ax[0].plot(t, F / 1000); ax[0].set_ylabel("contact force (kN)")
    for n in names:
        ax[1].plot(t, acc_g[f"{n}_head"], label=f"{n} head"); ax[1].plot(t, acc_g[f"{n}_upper"], "--", label=f"{n} trunk")
    ax[1].set_ylabel("acceleration (g)"); ax[1].legend()
    ax[2].plot(t, rec["vx"]); ax[2].set_ylabel("forward speed (m/s)"); ax[2].legend(names); ax[2].set_xlabel("time after contact (s)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "tackle.png"), dpi=120)
    print(f"\nSaved {OUT}\\tackle.osim, tackle_states.sto, tackle.png")


if __name__ == "__main__":
    main()
