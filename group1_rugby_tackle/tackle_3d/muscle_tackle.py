"""Way 3 demo: two OpenSim Rajagopal 2016 full-body musculoskeletal models collide on the pitch.

Model: Rajagopal 2016 (80 Millard leg muscles; trunk/arms have no muscles in this model, so they get passive
spring-dampers like the rag-doll). Both players use the generic 75 kg / 1.70 m model (not scaled).
Muscles: rigid tendon + no activation dynamics (fast), constant activation ACT = bracing. No controller keeps the
players balanced: with constant activation they would sag anyway, so only the first ~0.3 s (the hit) means much.
Contact: Hunt-Crossley spheres on the bodies, person-person pairwise (no self-contact) + every sphere with the pitch.
Same angle convention and start (closest spheres GAP apart, at the pitch centre) as tackle_3d.py.

Out (outputs/): muscle_tackle.osim + muscle_tackle_states.sto (GUI) + muscle_tackle.gif
Run:  python muscle_tackle.py
"""
import copy
import glob
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import opensim as osim

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tackle_2person"))
import tackle_2person as T2  # noqa: E402  reuse contact_force, spring, hic, contact constants
from rugby_field import CENTER_Z, add_field, lines  # noqa: E402

osim.Logger.setLevelString("warn")

# ========================= scenario (knobs) =========================
CARRIER = dict(speed=3.0, lean=10.0, arms=20.0)
TACKLER = dict(angle=45.0, speed=5.0, lean=30.0, arms=60.0)   # angle: 0 front, 90 carrier's left, 180 behind
ACT = 0.2             # constant muscle activation (0-1) of all 80 muscles = bracing. No data: a sweep knob
DURATION = 1.0        # s of physics after first contact
APPROACH = 1.0        # s of constant-speed run-up added to the .sto / GIF (visual only)
GAP, DT, ACCURACY = 0.02, 0.002, 1e-3
# ===================================================================
MODEL = (sorted(glob.glob(os.path.join(os.path.expanduser("~"), "Documents", "OpenSim", "*", "Models", "Rajagopal", "Rajagopal2016.osim")))
         or [os.path.join(HERE, "Rajagopal2016.osim")])[-1]   # any installed OpenSim GUI version, else a copy next to this file
OUT = os.path.join(HERE, "outputs")
PEOPLE = ("c_", "t1_")

# contact spheres on Rajagopal bodies: name: (body, centre in body frame, radius). Positions are eyeballed from the
# model's joint locations (shoulder at torso y 0.37, knee at femur y -0.40): ponytail, check in the GUI
SPHERES = {
    "head": ("torso", (0.03, 0.60, 0), 0.10), "chest": ("torso", (0.07, 0.28, 0), 0.13),
    "chest_r": ("torso", (0.03, 0.26, 0.10), 0.12), "chest_l": ("torso", (0.03, 0.26, -0.10), 0.12),
    "belly": ("torso", (0.06, 0.05, 0), 0.14),
    "pelvis_r": ("pelvis", (-0.03, -0.05, 0.09), 0.11), "pelvis_l": ("pelvis", (-0.03, -0.05, -0.09), 0.11),
}
for s, z in (("_r", 1), ("_l", -1)):
    SPHERES.update({f"shoulder{s}": ("torso", (0.0, 0.37, z * 0.17), 0.07), f"uarm{s}": (f"humerus{s}", (0, -0.14, 0), 0.05),
                    f"hand{s}": (f"hand{s}", (0, -0.07, 0), 0.05), f"thigh{s}": (f"femur{s}", (0, -0.17, 0), 0.08),
                    f"knee{s}": (f"femur{s}", (0.02, -0.40, 0), 0.06), f"shank{s}": (f"tibia{s}", (0, -0.20, 0), 0.05),
                    f"heel{s}": (f"calcn{s}", (0.03, 0.03, 0), 0.03), f"midfoot{s}": (f"calcn{s}", (0.15, 0.02, 0), 0.025),
                    f"toe{s}": (f"toes{s}", (0.04, 0.0, 0), 0.02)})
FEET = tuple(g for g in SPHERES if g.startswith(("heel", "midfoot", "toe")))
BODY = tuple(g for g in SPHERES if g not in FEET)
# passive spring-dampers for the joints without muscles (rag-doll values, Nm/rad, Nm*s/rad, 70 kg)
PASSIVE = {"lumbar_extension": (800, 50), "lumbar_bending": (800, 50), "lumbar_rotation": (800, 50),
           "mtp_angle": (20, 1), **{c: (30, 3) for c in ("arm_flex", "arm_add", "arm_rot")},
           "elbow_flex": (10, 1), "pro_sup": (5, 0.5), "wrist_flex": (5, 0.5), "wrist_dev": (5, 0.5)}
KEEP_SETS = ("BodySet", "JointSet", "ForceSet", "ConstraintSet")
NOT_PREFIXED = {"", ".", "..", "ground", "bodyset", "jointset", "forceset", "constraintset", "componentset", "contactgeometryset"}


def prefixed_copy(root, p):
    """Rename every component of one person (names, socket paths, coordinate references) with prefix p."""
    r = copy.deepcopy(root)
    path = lambda txt: " ".join("/".join(s if s in NOT_PREFIXED else p + s for s in tok.split("/")) for tok in txt.split())  # noqa: E731
    for parent in r.iter():   # only components (set members, coordinates, joint frames); name="function" etc. are properties
        for el in parent:
            if parent.tag in ("objects", "coordinates", "frames") and "name" in el.attrib:
                el.attrib["name"] = p + el.attrib["name"]
    for el in r.iter():
        if el.text and el.text.strip() and (el.tag.startswith("socket_") or el.tag in
                                            ("coordinates", "coordinate", "independent_coordinate_names", "dependent_coordinate_name", "wrap_object")):
            el.text = path(el.text)
    return r


def two_people_xml(path):
    """One .osim with both players: Rajagopal copied twice, prefixed, sets merged. Markers dropped."""
    doc = ET.parse(MODEL)
    model = doc.getroot().find("Model")
    people = [prefixed_copy(model, p) for p in PEOPLE]
    for tag in KEEP_SETS:
        objs = model.find(tag).find("objects")
        for child in list(objs):
            objs.remove(child)
        for person in people:
            for child in person.find(tag).find("objects"):
                objs.append(child)
    model.find("MarkerSet").find("objects").clear()
    model.attrib["name"] = "muscle_tackle"
    doc.write(path)


def build():
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, "_two_rajagopal.osim")
    two_people_xml(tmp)
    model = osim.Model(tmp)
    for c in model.getCoordinateSet():   # Rajagopal clamps pelvis_tx/tz to +-3..5 m: the pitch centre is at z = -20
        c.set_clamped(False)
    floor = add_field(model)
    for p in PEOPLE:
        for g, (body, c, r) in SPHERES.items():
            model.addContactGeometry(osim.ContactSphere(r, osim.Vec3(*c), model.getBodySet().get(p + body), p + g))
        for g in SPHERES:
            model.addForce(T2.contact_force(f"ground_{p}{g}", [floor.getName(), p + g], T2.GROUND_K, T2.GROUND_C, T2.MU))
        for c in model.getCoordinateSet():
            n = c.getName()
            base = n[len(p):]
            key = base[:-2] if base.endswith(("_r", "_l")) else base
            if n.startswith(p) and key in PASSIVE:
                k, d = PASSIVE[key]
                model.addForce(T2.spring(n, k, d, 0.0))   # rest = start posture, set below
        for j, lo, hi in (("knee_angle", 0, 120), ("elbow_flex", 0, 150)):   # deg: no hyperextension
            for s in ("_r", "_l"):
                model.addForce(osim.CoordinateLimitForce(f"{p}{j}{s}", hi, 50, lo, 50, 0.5, 5))
    for ga in BODY:   # person-person, sphere by sphere
        for gb in BODY:
            model.addForce(T2.contact_force(f"body_{ga}__{gb}", [PEOPLE[0] + ga, PEOPLE[1] + gb], T2.BODY_K, T2.BODY_C, 0.3))

    ctrl = osim.PrescribedController()
    ctrl.setName("bracing")
    for m in model.getMuscles():
        m.set_ignore_tendon_compliance(True)
        m.set_ignore_activation_dynamics(True)
        ctrl.addActuator(m)
        ctrl.prescribeControlForActuator(m.getName(), osim.Constant(ACT))
    model.addController(ctrl)
    model.finalizeConnections()
    state = model.initSystem()

    cs = model.getCoordinateSet()
    starts = {}
    for p, d, heading in ((PEOPLE[0], CARRIER, 0.0), (PEOPLE[1], TACKLER, TACKLER["angle"] + 180.0)):
        pose = {"pelvis_rotation": heading, "lumbar_extension": -d["lean"], "hip_flexion_r": 0.5 * d["lean"],
                "hip_flexion_l": 0.5 * d["lean"], "knee_angle_r": 15, "knee_angle_l": 15, "ankle_angle_r": 5, "ankle_angle_l": 5,
                "arm_flex_r": d["arms"], "arm_flex_l": d["arms"], "elbow_flex_r": 30, "elbow_flex_l": 30}
        for c, v in pose.items():
            cs.get(p + c).setValue(state, np.radians(v), False)
        h = np.radians(heading)
        cs.get(p + "pelvis_tx").setSpeedValue(state, d["speed"] * np.cos(h))
        cs.get(p + "pelvis_tz").setSpeedValue(state, -d["speed"] * np.sin(h))
        cs.get(p + "pelvis_tz").setValue(state, CENTER_Z, False)
        starts[p] = pose
    model.assemble(state)   # knee_beta coupler
    for p in PEOPLE:
        model.realizePosition(state)
        low = min(centre(model, state, p + g)[1] - radius(model, p + g) for g in FEET)
        ty = cs.get(p + "pelvis_ty")
        ty.setValue(state, ty.getValue(state) - low, False)
    place(model, state, np.radians(TACKLER["angle"]))
    # spring rest angles = start posture (the posture the player "holds")
    fs = model.getForceSet()
    for i in range(fs.getSize()):
        s = osim.SpringGeneralizedForce.safeDownCast(fs.get(i))
        if s:
            s.setRestLength(cs.get(s.getName()[:-len("_spring")]).getValue(state))
    model.realizePosition(state)
    return model, state


def centre(model, state, geom):
    g = osim.ContactSphere.safeDownCast(model.getContactGeometrySet().get(geom))
    c = g.getFrame().findStationLocationInGround(state, g.get_location())
    return np.array([c.get(0), c.get(1), c.get(2)])


def radius(model, geom):
    return osim.ContactSphere.safeDownCast(model.getContactGeometrySet().get(geom)).getRadius()


def place(model, state, angle):
    """Move the tackler along the line from the carrier at `angle` until the closest sphere pair is GAP apart."""
    cs = model.getCoordinateSet()
    u = np.array([np.cos(angle), 0.0, -np.sin(angle)])
    tx, tz = cs.get(PEOPLE[1] + "pelvis_tx"), cs.get(PEOPLE[1] + "pelvis_tz")
    tx.setValue(state, 3 * u[0], False)
    tz.setValue(state, CENTER_Z + 3 * u[2], False)
    for _ in range(20):
        model.realizePosition(state)
        clear = min(np.linalg.norm(centre(model, state, PEOPLE[1] + a) - centre(model, state, PEOPLE[0] + b))
                    - radius(model, PEOPLE[1] + a) - radius(model, PEOPLE[0] + b) for a in BODY for b in BODY)
        if abs(clear - GAP) < 1e-4:
            break
        tx.setValue(state, tx.getValue(state) - (clear - GAP) * u[0], False)
        tz.setValue(state, tz.getValue(state) - (clear - GAP) * u[2], False)


def run():
    model, state = build()
    model.printToXML(os.path.join(OUT, "muscle_tackle.osim"))
    os.remove(os.path.join(OUT, "_two_rajagopal.osim"))
    manager = osim.Manager(model)
    manager.setIntegratorAccuracy(ACCURACY)
    manager.setIntegratorMaximumStepSize(1e-3)
    state.setTime(0)
    manager.initialize(state)
    torso = {p: model.getBodySet().get(p + "torso") for p in PEOPLE}
    head = osim.Vec3(*SPHERES["head"][1])
    t_all, lin, ang = [], {p: [] for p in PEOPLE}, {p: [] for p in PEOPLE}
    t0 = time.time()
    for t in np.arange(0, DURATION + DT / 2, DT):
        if t > 0:
            state = manager.integrate(t)
        model.realizeAcceleration(state)
        for p, b in torso.items():   # head is welded to the torso in Rajagopal: head point on the torso
            a = b.findStationAccelerationInGround(state, head)
            w = b.getAngularAccelerationInGround(state)
            lin[p].append(np.linalg.norm([a.get(i) for i in range(3)]) / 9.81)
            ang[p].append(np.linalg.norm([w.get(i) for i in range(3)]))
        t_all.append(t)
    print(f"simulated {DURATION} s in {time.time() - t0:.0f} s")
    write_with_approach(model, manager.getStatesTable())
    return model, np.array(t_all), {p: np.array(v) for p, v in lin.items()}, {p: np.array(v) for p, v in ang.items()}


def write_with_approach(model, sim):
    labels = list(sim.getColumnLabels())
    out = osim.TimeSeriesTable()
    out.setColumnLabels(sim.getColumnLabels())
    out.addTableMetaDataString("inDegrees", "no")
    first = sim.getRowAtIndex(0)
    vel = {}
    for p, d, heading in ((PEOPLE[0], CARRIER, 0.0), (PEOPLE[1], TACKLER, TACKLER["angle"] + 180.0)):
        h = np.radians(heading)
        vel[labels.index(f"/jointset/{p}ground_pelvis/{p}pelvis_tx/value")] = d["speed"] * np.cos(h)
        vel[labels.index(f"/jointset/{p}ground_pelvis/{p}pelvis_tz/value")] = -d["speed"] * np.sin(h)
    for t in np.arange(0, APPROACH, 0.01):
        row = osim.RowVector(first)
        for i, v in vel.items():
            row[i] = first[i] + v * (t - APPROACH)
        out.appendRow(t, row)
    times = sim.getIndependentColumn()
    for k in range(sim.getNumRows()):
        out.appendRow(APPROACH + times[k], sim.getRowAtIndex(k))
    osim.STOFileAdapter.write(out, os.path.join(OUT, "muscle_tackle_states.sto"))


def animate(model, path, fps=25, slow=4):
    """Side + top view stick figures (joint centres) from the written .sto."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    table = osim.TimeSeriesTable(os.path.join(OUT, "muscle_tackle_states.sto"))
    labels = list(table.getColumnLabels())
    times = np.array(table.getIndependentColumn())
    state = model.initSystem()
    coords = [(labels.index(f"{c.getAbsolutePathString()}/value"), c) for c in model.getCoordinateSet()]
    bodies = model.getBodySet()
    chain_def = [[("pelvis", (0, 0, 0)), ("torso", (0, 0, 0)), ("torso", (0, 0.42, 0)), ("torso", SPHERES["head"][1])]]
    for s in ("_r", "_l"):
        chain_def.append([("femur" + s, (0, 0, 0)), ("tibia" + s, (0, 0, 0)), ("talus" + s, (0, 0, 0)), ("toes" + s, (0.04, 0, 0))])
        chain_def.append([("torso", (0, 0.42, 0)), ("humerus" + s, (0, 0, 0)), ("ulna" + s, (0, 0, 0)), ("hand" + s, (0, -0.07, 0))])

    def frame(row):
        for i, c in coords:
            c.setValue(state, row[i], False)
        model.realizePosition(state)
        return {p: [np.array([[bodies.get(p + b).findStationLocationInGround(state, osim.Vec3(*x)).get(k) for k in range(3)]
                              for b, x in ch]) for ch in chain_def] for p in PEOPLE}

    ts, t = [], times[0]
    while t <= times[-1]:
        ts.append(t)
        t += (1 / fps) / (slow if t >= APPROACH - 0.05 else 1)
    idx = [i for i in (int(np.searchsorted(times, x)) for x in ts) if i < len(times)]
    frames = [frame(table.getRowAtIndex(i).to_numpy()) for i in idx]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.2, 1]})
    for _, x, z, hx, hz in lines():
        a2.add_patch(plt.Rectangle((x - hx, CENTER_Z + z - hz), 2 * hx, 2 * hz, color="white", zorder=1))
    a2.set_facecolor("#3a8c3a")
    a1.axhline(0, color="#3a8c3a", lw=4)
    allp = np.concatenate([np.concatenate(f[p]) for f in frames for p in f])
    cx, cz = allp[:, 0].mean(), allp[:, 2].mean()
    span = max(np.ptp(allp[:, 0]), np.ptp(allp[:, 2]), 3) / 2 + 0.5
    a1.set_xlim(cx - span, cx + span); a1.set_ylim(-0.1, 2.1); a1.set_aspect("equal")
    a2.set_xlim(cx - span, cx + span); a2.set_ylim(cz - span, cz + span); a2.set_aspect("equal")
    a1.set_title("side view, Rajagopal muscle models"); a2.set_title("top view (red = ball carrier)")
    colors = {PEOPLE[0]: "tab:red", PEOPLE[1]: "tab:blue"}
    art = {p: ([a1.plot([], [], "-o", color=colors[p], lw=3, ms=3)[0] for _ in chain_def],
               [a2.plot([], [], "-o", color=colors[p], lw=3, ms=3, zorder=3)[0] for _ in chain_def]) for p in PEOPLE}
    label = a1.text(0.02, 0.95, "", transform=a1.transAxes)
    fig.tight_layout()

    def draw(k):
        out = [label]
        for p, (side, top) in art.items():
            for ln, ch in zip(side, frames[k][p]):
                ln.set_data(ch[:, 0], ch[:, 1])
            for ln, ch in zip(top, frames[k][p]):
                ln.set_data(ch[:, 0], ch[:, 2])
            out += side + top
        t = times[idx[k]] - APPROACH
        label.set_text(f"t = {t:+.2f} s" + (f"  (slow x{slow})" if t >= -0.05 else "  run-up"))
        return out

    FuncAnimation(fig, draw, frames=len(frames)).save(path, writer=PillowWriter(fps=fps))
    return path


def main():
    model, t, lin, ang = run()
    hit = t <= 0.3
    for p, role in zip(PEOPLE, ("carrier", "tackler")):
        print(f"{p[:-1]} ({role}): head hit {lin[p][hit].max():.1f} g / {ang[p][hit].max():.0f} rad/s2, "
              f"HIC15 {T2.hic(t[hit], lin[p][hit]):.1f} | whole {lin[p].max():.1f} g, HIC15 {T2.hic(t, lin[p]):.1f}")
    print("saved", animate(model, os.path.join(OUT, "muscle_tackle.gif")))


if __name__ == "__main__":
    main()
