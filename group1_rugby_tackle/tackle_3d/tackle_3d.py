"""3D rugby tackle on the pitch: one ball carrier, 1-3 tacklers coming from any angle (0-360 deg).

Each person = 3D rag-doll, 13 bodies: trunk(+pelvis), head, and left/right thigh, shank, foot, upper arm, forearm+hand.
Free base (6 DOF); ball joints at neck, shoulders, hips; pin joints at elbows, knees, ankles. Every joint = passive
spring-damper (stand-in for muscle tone, NOT muscles), same values as the 2D model split over two sides.
Sizes from height, masses from de Leva 1996 (male, per side). Contact = Hunt-Crossley spheres, person-to-person
pairwise (no self-contact) and every sphere with the pitch.

Person frame: x forward, y up, z to the right. Angle convention (seen from above, carrier runs along +x):
  0 = tackler comes from the front (head-on), 90 = from the carrier's left, 180 = from behind, 270 = from the right.
Physics starts at contact (closest spheres GAP apart); the run-up in the .sto is a constant-speed slide for viewing.

Out (outputs/): tackle3d.osim + tackle3d_states.sto (GUI: File > Open Model, File > Load Motion), tackle3d.gif
Run:  python tackle_3d.py
"""
import os
import sys

import numpy as np
import opensim as osim

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tackle_2person"))
import tackle_2person as T2  # noqa: E402  reuse: rod_inertia, contact_force, spring, hic, contact constants
from rugby_field import CENTER_Z, add_field  # noqa: E402

osim.Logger.setLevelString("warn")

# ========================= scenario (knobs) =========================
CARRIER = dict(H=1.85, mass=95.0, speed=3.0, lean=10.0, arms=20.0)
TACKLERS = [  # angle deg (see convention above), delay s (arrives later than first contact), body + approach
    dict(angle=45.0, H=1.80, mass=85.0, speed=5.0, lean=30.0, arms=60.0),
]
DURATION = 1.5        # s of physics after first contact (hit + fall)
APPROACH = 1.0        # s of run-up shown in the .sto / GIF (visual only)
GAP = 0.02            # m between closest spheres at t = 0
DT = 0.002            # s output sampling
ACCURACY = 1e-3       # same as tackle_dataset.py
# ===================================================================
JOINT_KC = T2.JOINT_KC                  # 2D values for a 70 kg person; limbs split over 2 sides below
BODY_C, GROUND_K, GROUND_C, MU = T2.BODY_C, T2.GROUND_K, T2.GROUND_C, T2.MU
# person-person stiffness: the 2D value (2e5) let the small 3D spheres sink ~16 cm into each other (bodies passed
# through). Sweep (shoulder drive): 2e5 ~20 cm, 1e6 ~7 cm, 3e6 ~4 cm (= soft tissue), 1e7 ~2 cm sink.
# CALIBRATED (calibrate.py, 2026-12-16): BODY_K 3e6 + BODY_C 0.3 + SPHERE_SCALE 1.0 reproduce Seminati et al. 2015 (50 kg bag at
# 4.06 m/s into a standing tackler): bag 8.64 g vs measured 8.80 +- 0.60 g (-0.27 SD), 4.6 kN, 4.6 cm overlap, 52 ms contact.
# Fitted to the bag IMU, not the 1.96 kN pressure-sensor force (see FIT_ON in calibrate.py). One benchmark only: whole
# player-vs-player tackles are not validated yet (next: calibrate.py --validate vs mouthguard head g).
BODY_K = 3e6
SPHERE_SCALE = 1.0    # x radius of the person-person spheres (soft tissue thickness); calibrate.py sweeps it with BODY_K/BODY_C
TACKLE_X, TACKLE_Z = 0.0, 0.0   # m: collision at the ground origin = the OpenSim GUI's view / rotation centre (still on the pitch)
OUT = os.path.join(HERE, "outputs")

# de Leva 1996 male mass fractions, PER SIDE for limbs (2D SEG = left+right); length / height as in 2D
SEG = {"upper": (0.4346, 0.340), "head": (0.0694, 0.130), "thigh": (0.1416, 0.245), "shank": (0.0433, 0.246),
       "foot": (0.0137, 0.152), "uarm": (0.0271, 0.186), "farm": (0.0223, 0.254)}
LIMBS = ("thigh", "shank", "foot", "uarm", "farm")
HIP_W, SHOULDER_W = 0.05, 0.115         # half hip-joint / shoulder width / height. ponytail: rough anthropometry
ANKLE_H, SHOULDER_H = T2.ANKLE_H, T2.SHOULDER_H
# person-person spheres: 3D needs the trunk, pelvis and limbs covered or bodies slip through the gaps
BODY_SPHERES = ("chest", "chest_r", "chest_l", "belly", "pelvis_r", "pelvis_l", "head") + tuple(
    f"{g}{s}" for g in ("shoulder", "uarm", "hand", "thigh", "knee", "shank") for s in ("_r", "_l"))


def add_person(model, n, H, mass, color):
    L = {s: f * H for s, (_, f) in SEG.items()}
    b = {}
    for s, (mf, _) in SEG.items():
        for side in (("_r", "_l") if s in LIMBS else ("",)):
            up = 1 if s in ("upper", "head") else -1
            com = osim.Vec3(0.3 * L["foot"], -ANKLE_H * H / 2, 0) if s == "foot" else osim.Vec3(0, up * 0.45 * L[s], 0)
            b[s + side] = osim.Body(f"{n}_{s}{side}", mf * mass, com, T2.rod_inertia(mf * mass, L[s]))
            model.addBody(b[s + side])

    def joint(kind, jname, parent, loc, child, coords):
        j = kind(f"{n}_{jname}", b[parent] if parent else model.getGround(), osim.Vec3(*loc), osim.Vec3(0),
                 b[child], osim.Vec3(0), osim.Vec3(0))
        for i, c in enumerate(coords):
            j.upd_coordinates(i).setName(f"{n}_{jname}_{c}" if c else f"{n}_{jname}")
        model.addJoint(j)

    joint(osim.FreeJoint, "base", None, (0, 0, 0), "upper", ("rx", "ry", "rz", "tx", "ty", "tz"))
    joint(osim.BallJoint, "neck", "upper", (0, L["upper"], 0), "head", ("rx", "ry", "rz"))
    for side, sz in (("_r", 1), ("_l", -1)):
        joint(osim.BallJoint, "hip" + side, "upper", (0, 0, sz * HIP_W * H), "thigh" + side, ("rx", "ry", "rz"))
        joint(osim.PinJoint, "knee" + side, "thigh" + side, (0, -L["thigh"], 0), "shank" + side, ("",))
        joint(osim.PinJoint, "ankle" + side, "shank" + side, (0, -L["shank"], 0), "foot" + side, ("",))
        joint(osim.BallJoint, "shoulder" + side, "upper", (0, SHOULDER_H * H, sz * SHOULDER_W * H), "uarm" + side, ("rx", "ry", "rz"))
        joint(osim.PinJoint, "elbow" + side, "uarm" + side, (0, -L["uarm"], 0), "farm" + side, ("",))

    ah, fl, rf = ANKLE_H * H, L["foot"], 0.04
    spheres = {"chest": ("upper", (0.04, 0.70 * L["upper"], 0), 0.14), "belly": ("upper", (0.04, 0.30 * L["upper"], 0), 0.15),
               "head": ("head", (0, 0.5 * L["head"], 0), 0.10)}
    for side, sz in (("_r", 1), ("_l", -1)):
        spheres.update({"shoulder" + side: ("upper", (0.03, SHOULDER_H * H, sz * SHOULDER_W * H), 0.08),
                        "chest" + side: ("upper", (0.02, 0.65 * L["upper"], sz * 0.10), 0.12),
                        "pelvis" + side: ("upper", (0.0, 0.05 * L["upper"], sz * 0.09), 0.12),
                        "uarm" + side: ("uarm" + side, (0, -0.5 * L["uarm"], 0), 0.05),
                        "hand" + side: ("farm" + side, (0, -L["farm"], 0), 0.05),
                        "thigh" + side: ("thigh" + side, (0.01, -0.45 * L["thigh"], 0), 0.08),
                        "knee" + side: ("thigh" + side, (0.03, -L["thigh"], 0), 0.06),
                        "shank" + side: ("shank" + side, (0.01, -0.5 * L["shank"], 0), 0.05),
                        "heel" + side: ("foot" + side, (-0.2 * fl, -ah + rf, 0), rf),
                        "toe" + side: ("foot" + side, (0.75 * fl, -ah + rf, 0), rf)})
    for g, (body, c, r) in spheres.items():
        r = r if g.startswith(("heel", "toe")) else r * SPHERE_SCALE
        model.addContactGeometry(osim.ContactSphere(r, osim.Vec3(*c), b[body], f"{n}_{g}"))

    shapes = {"upper": osim.Ellipsoid(0.12, L["upper"] / 2, 0.18), "head": osim.Sphere(0.10)}
    for side in ("_r", "_l"):
        shapes.update({"thigh" + side: osim.Cylinder(0.07, L["thigh"] / 2), "shank" + side: osim.Cylinder(0.05, L["shank"] / 2),
                       "uarm" + side: osim.Cylinder(0.04, L["uarm"] / 2), "farm" + side: osim.Cylinder(0.035, L["farm"] / 2),
                       "foot" + side: osim.Brick(osim.Vec3(fl / 2, ah / 2, 0.05))})
    for s, shape in shapes.items():
        base = s.split("_")[0]
        pos = {"upper": (0, L["upper"] / 2, 0), "head": (0, 0.5 * L["head"], 0),
               "foot": (0.3 * fl, -ah / 2, 0)}.get(base, (0, -L[base] / 2, 0))
        frame = osim.PhysicalOffsetFrame(f"{n}_{s}_viz", b[s], osim.Transform(osim.Vec3(*pos)))
        b[s].addComponent(frame)
        shape.setColor(color)
        frame.attachGeometry(shape)


# Tackle techniques (tackle_techniques.pdf panels 1-3). ABSOLUTE angles in deg, seen from the side, + = forward:
# lean = trunk from vertical, thigh/shank/arms = segment from vertical-down, head = head pitch from vertical,
# ankle = relative (default keeps the foot flat), lift = lowest point above the grass (m), vy = vertical speed (m/s).
# ponytail: poses are eyeballed from coaching descriptions, not measured; the run-up / take-off is not simulated.
TECHNIQUES = {
    "upright": dict(lean=10, thigh=10, shank=-5, arms=70, elbow=30, head=5),
    "shoulder": dict(lean=45, thigh=35, shank=-20, arms=80, elbow=40, head=20),
    "dive": dict(lean=75, thigh=-60, shank=-70, ankle=-30, arms=120, elbow=10, head=40, lift=0.15, vy=-0.5),
    "dive_chest": dict(lean=75, thigh=-60, shank=-70, ankle=-30, arms=120, elbow=10, head=40, lift=0.65, vy=0.0),   # airborne at chest height
}


# Head position of the tackler (World Rugby coaching: "cheek to cheek", head beside the carrier). Default "front" = the
# behaviour of every dataset before 2026-12-17 (body centre aimed at the carrier: a leaning tackler leads with the head).
# Real-match injury rate: head in front of the carrier 69.4 vs head beside 2.7 per 1000 tackles (PubMed 29162618).
# ponytail: "beside" always puts the head to the tackler's LEFT (right shoulder leads); the mirror side is not modelled.
HEAD_POS = ("front", "beside")
HEAD_CLEAR = 0.35     # m sideways from the carrier's chest line to the tackler's head centre: trunk half-width 0.22 + head 0.10 + 0.03


def posture(p):
    """Rest/start joint angles (deg, rotation about the person's own z) + lift/vy, from p["technique"] or lean/arms."""
    t = TECHNIQUES.get(p.get("technique"))
    if t is None:   # free pose from lean / arms (dataset default)
        lean, arms = p["lean"], p["arms"]
        return {"base_rz": -lean, "hip": lean, "knee": -10, "ankle": 10, "shoulder": arms + 0.5 * lean, "elbow": 30,
                "neck": lean / 2, "lift": 0.0, "vy": 0.0}
    L = t["lean"]
    return {"base_rz": -L, "hip": t["thigh"] + L, "knee": t["shank"] - t["thigh"], "ankle": t.get("ankle", -t["shank"]),
            "shoulder": t["arms"] + L, "elbow": t["elbow"], "neck": L - t["head"], "lift": t.get("lift", 0.0), "vy": t.get("vy", 0.0)}


def add_joint_forces(model, n, mass, q0):
    s = mass / 70
    for j, (k, c) in JOINT_KC.items():
        per_side = 0.5 if j != "neck" else 1.0       # 2D lumped two legs/arms into one
        names = [f"{n}_{j}"] if j == "neck" else [f"{n}_{j}_r", f"{n}_{j}_l"]
        for jn in names:
            if j in ("hip", "shoulder", "neck"):     # ball joint: same K on all 3 axes, sagittal rest from posture
                for ax in ("rx", "ry", "rz"):
                    rest = np.radians(q0[j]) if ax == "rz" else 0.0
                    model.addForce(T2.spring(f"{jn}_{ax}", k * s * per_side, c * s * per_side, rest))
            else:
                model.addForce(T2.spring(jn, k * s * per_side, c * s * per_side, np.radians(q0[j])))
    for j, lo, hi in (("knee", -150, 0), ("elbow", 0, 150)):   # knee bends back only, elbow forward only
        for side in ("_r", "_l"):
            model.addForce(osim.CoordinateLimitForce(f"{n}_{j}{side}", hi, 50, lo, 50, 0.5, 5))


def set_pose(model, state, n, p, heading):
    """Start pose, heading, speed of person n at the tackle point; feet on the grass (or lowest point at lift)."""
    cs = model.getCoordinateSet()
    q0 = posture(p)
    cs.get(f"{n}_base_ry").setValue(state, np.radians(heading), False)
    cs.get(f"{n}_base_rz").setValue(state, np.radians(q0["base_rz"]), False)
    for j in ("hip", "shoulder"):
        for side in ("_r", "_l"):
            cs.get(f"{n}_{j}{side}_rz").setValue(state, np.radians(q0[j]), False)
    cs.get(f"{n}_neck_rz").setValue(state, np.radians(q0["neck"]), False)
    for j in ("knee", "ankle", "elbow"):
        for side in ("_r", "_l"):
            cs.get(f"{n}_{j}{side}").setValue(state, np.radians(q0[j]), False)
    h = np.radians(heading)
    cs.get(f"{n}_base_tx").setSpeedValue(state, p["speed"] * np.cos(h))
    cs.get(f"{n}_base_tz").setSpeedValue(state, -p["speed"] * np.sin(h))
    cs.get(f"{n}_base_tx").setValue(state, TACKLE_X, False)
    cs.get(f"{n}_base_tz").setValue(state, TACKLE_Z, False)
    model.realizePosition(state)
    on = ("heel_r", "heel_l", "toe_r", "toe_l") if q0["lift"] == 0 else BODY_SPHERES + ("heel_r", "heel_l", "toe_r", "toe_l")
    low = min(centre(model, state, f"{n}_{g}")[1] - radius(model, f"{n}_{g}") for g in on)
    cs.get(f"{n}_base_ty").setValue(state, q0["lift"] - low, False)   # standing: feet on grass; airborne: lowest point at lift
    cs.get(f"{n}_base_ty").setSpeedValue(state, q0["vy"])


def build(carrier=CARRIER, tacklers=TACKLERS):
    """Returns model, state, people list [(name, role, dict, heading_deg)]."""
    model = osim.Model()
    model.setName("rugby_tackle_3d")
    model.setGravity(osim.Vec3(0, -9.81, 0))
    floor = add_field(model)
    people = [("c", "carrier", carrier, 0.0)] + [(f"t{i + 1}", "tackler", t, t["angle"] + 180.0) for i, t in enumerate(tacklers)]
    colors = [osim.Vec3(0.9, 0.3, 0.2)] + [osim.Vec3(0.2, 0.4, 0.9)] * len(tacklers)
    for (n, _, p, _), col in zip(people, colors):
        add_person(model, n, p["H"], p["mass"], col)
        add_joint_forces(model, n, p["mass"], posture(p))

    ground = BODY_SPHERES + ("heel_r", "heel_l", "toe_r", "toe_l")
    for n, *_ in people:
        for g in ground:   # one force per sphere: pairs only with the floor
            model.addForce(T2.contact_force(f"ground_{n}_{g}", [floor.getName(), f"{n}_{g}"], GROUND_K, GROUND_C, MU))
    for i, (a, *_) in enumerate(people):         # person-person, sphere by sphere: no self-contact
        for b_, *_ in people[i + 1:]:
            for ga in BODY_SPHERES:
                for gb in BODY_SPHERES:
                    model.addForce(T2.contact_force(f"body_{a}_{ga}__{b_}_{gb}", [f"{a}_{ga}", f"{b_}_{gb}"], BODY_K, BODY_C, 0.3))
    model.finalizeConnections()

    state = model.initSystem()
    for n, role, p, heading in people:
        set_pose(model, state, n, p, heading)
    for n, role, p, heading in people[1:]:
        # place along the RELATIVE motion (carrier runs too), so the two always meet; record the side actually hit
        h = np.radians(heading)
        v_rel = p["speed"] * np.array([np.cos(h), 0.0, -np.sin(h)]) - np.array([carrier["speed"], 0.0, 0.0])
        u = -v_rel / np.linalg.norm(v_rel)        # where the tackler sits, seen from the carrier
        p["contact_angle"] = float(np.degrees(np.arctan2(-u[2], u[0])) % 360)
        p["closing_speed"] = float(np.linalg.norm(v_rel))
        extra = p.get("delay", 0.0) * p["closing_speed"]
        placed = [m for m, *_ in people[1:people.index((n, role, p, heading))]]
        for _ in range(30):   # tacklers from nearly the same side would start inside each other: push this one back
            place(model, state, n, u, extra, beside=p.get("head_pos", "front") == "beside")
            model.realizePosition(state)
            clear = min((np.linalg.norm(centre(model, state, f"{n}_{a}") - centre(model, state, f"{m}_{b}"))
                         - radius(model, f"{n}_{a}") - radius(model, f"{m}_{b}")
                         for m in placed for a in BODY_SPHERES for b in BODY_SPHERES), default=1.0)
            if clear >= GAP:
                break
            extra += GAP - clear + 0.02
        p["start_gap"] = extra
    model.realizePosition(state)
    return model, state, people


def centre(model, state, geom):
    g = osim.ContactSphere.safeDownCast(model.getContactGeometrySet().get(geom))
    c = g.getFrame().findStationLocationInGround(state, g.get_location())
    return np.array([c.get(0), c.get(1), c.get(2)])


def radius(model, geom):
    return osim.ContactSphere.safeDownCast(model.getContactGeometrySet().get(geom)).getRadius()


def place(model, state, n, u, extra, beside=False):
    """Put tackler n on the line from the carrier along unit vector u so the closest sphere pair is GAP apart
    (+ `extra` m further out, so a delayed tackler arrives later).
    beside = False: the tackler's body centre travels at the carrier's centre (head in line = "front").
    beside = True : slid sideways until his head travels HEAD_CLEAR m to his LEFT of the carrier's chest line, so the
                    head passes beside the carrier and the right shoulder / chest makes the contact."""
    cs = model.getCoordinateSet()
    tx, tz = cs.get(f"{n}_base_tx"), cs.get(f"{n}_base_tz")
    tx.setValue(state, TACKLE_X + 3 * u[0], False)
    tz.setValue(state, TACKLE_Z + 3 * u[2], False)
    for _ in range(20):   # move along u until the clearance is GAP (closest pair changes as it moves: iterate)
        model.realizePosition(state)
        if beside:        # sideways = horizontal, perpendicular to u
            perp = lambda v: (lambda w: w - (w @ u) * u)(np.array([v[0], 0.0, v[2]]))   # noqa: E731
            left = perp(centre(model, state, f"{n}_shoulder_l") - centre(model, state, f"{n}_shoulder_r"))
            shift = HEAD_CLEAR * left / np.linalg.norm(left) - perp(centre(model, state, f"{n}_head") - centre(model, state, "c_chest"))
            tx.setValue(state, tx.getValue(state) + shift[0], False)
            tz.setValue(state, tz.getValue(state) + shift[2], False)
            model.realizePosition(state)
        clear = min(np.linalg.norm(centre(model, state, f"{n}_{a}") - centre(model, state, f"c_{b}"))
                    - radius(model, f"{n}_{a}") - radius(model, f"c_{b}") for a in BODY_SPHERES for b in BODY_SPHERES)
        step = clear - GAP - extra
        if abs(step) < 1e-4:
            break
        tx.setValue(state, tx.getValue(state) - step * u[0], False)
        tz.setValue(state, tz.getValue(state) - step * u[2], False)


REGIONS = {"head": ("head",), "shoulder": ("shoulder_r", "shoulder_l"), "chest": ("chest", "chest_r", "chest_l"),
           "belly_pelvis": ("belly", "pelvis_r", "pelvis_l"), "arm": ("uarm_r", "uarm_l", "hand_r", "hand_l"),
           "thigh_knee": ("thigh_r", "thigh_l", "knee_r", "knee_l"), "shank": ("shank_r", "shank_l")}
# Head / neck injury criteria (added 2026-12-17; older datasets don't have these columns).
# BrIC (Takhounts et al. 2013, Stapp Car Crash J 57): sqrt(sum (w_i / w_iC)^2), w_i = peak |angular velocity| about the
# head's anatomical axes; critical values (CSDM-based) x = front-back 66.25, y = left-right 56.45, z = vertical 42.87 rad/s.
# Nij (FMVSS 208, Hybrid III 50th male intercepts): |Fz| / Fzc + |My| / Myc; tension 6806 N, compression 6160 N,
# flexion 310 Nm, extension 135 Nm. 1.0 = the regulation limit.
# ponytail: the rag-doll neck is one ball joint + spring (no cervical spine); My = the neck spring's flexion/extension
# moment, Fz = joint reaction along the head's long axis. Read them as relative neck load, not a dummy measurement.
BRIC_C = {"x": 66.25, "y": 56.45, "z": 42.87}
NIJ_C = {"tension": 6806.0, "compression": 6160.0, "flexion": 310.0, "extension": 135.0}
JOINTS = ("neck", "shoulder_r", "shoulder_l", "elbow_r", "elbow_l", "hip_r", "hip_l", "knee_r", "knee_l", "ankle_r", "ankle_l")


def run(save=True, carrier=CARRIER, tacklers=TACKLERS, tag=""):
    """Returns model, people, res. res: t, head_g / head_rad (per person), contact[person][sphere] = person-person
    contact force on that sphere (N, |F| summed over partners), joint[person][joint] = joint reaction |F| (N)."""
    model, state, people = build(carrier, tacklers)
    manager = osim.Manager(model)
    manager.setIntegratorAccuracy(ACCURACY)
    manager.setIntegratorMaximumStepSize(1e-3)
    state.setTime(0)
    manager.initialize(state)
    names = [n for n, *_ in people]
    heads = {n: model.getBodySet().get(f"{n}_head") for n in names}
    pair_forces = []   # (force, person a, sphere a, person b, sphere b)
    fs = model.getForceSet()
    for i in range(fs.getSize()):
        f = fs.get(i)
        if f.getName().startswith("body_"):
            (a, ga), (b, gb) = [x.split("_", 1) for x in f.getName()[5:].split("__")]
            pair_forces.append((f, a, ga, b, gb))
    joints = {n: {j: model.getJointSet().get(f"{n}_{j}") for j in JOINTS} for n in names}
    ground = model.getGround()
    cs = model.getCoordinateSet()
    neck_spring = {n: (osim.SpringGeneralizedForce.safeDownCast(fs.get(f"{n}_neck_rz_spring")), cs.get(f"{n}_neck_rz")) for n in names}
    res = {"t": [], "head_g": {n: [] for n in names}, "head_rad": {n: [] for n in names},
           "head_w": {n: [] for n in names}, "neck_Fz": {n: [] for n in names}, "neck_My": {n: [] for n in names},
           "contact": {n: {g: [] for g in BODY_SPHERES} for n in names}, "joint": {n: {j: [] for j in JOINTS} for n in names}}
    for t in np.arange(0, DURATION + DT / 2, DT):
        if t > 0:
            state = manager.integrate(t)
        model.realizeAcceleration(state)
        for n, b in heads.items():
            a, w = b.getLinearAccelerationInGround(state), b.getAngularAccelerationInGround(state)
            res["head_g"][n].append(np.linalg.norm([a.get(i) for i in range(3)]) / 9.81)
            res["head_rad"][n].append(np.linalg.norm([w.get(i) for i in range(3)]))
            # angular velocity in the head frame (x forward, y up, z right) -> anatomical axes for BrIC
            om = ground.expressVectorInAnotherFrame(state, b.getAngularVelocityInGround(state), b)
            res["head_w"][n].append([om.get(0), om.get(2), om.get(1)])   # BrIC x = front-back, y = left-right, z = vertical
            F = ground.expressVectorInAnotherFrame(state, joints[n]["neck"].calcReactionOnChildExpressedInGround(state).get(1), b)
            res["neck_Fz"][n].append(F.get(1))   # force from the trunk on the head along its long axis: + = compression
            spr, q = neck_spring[n]
            # spring moment on the head about the trunk's lateral axis. Head pitched forward (flexed) -> q below rest ->
            # moment > 0 resists it: + = flexion load, - = extension load
            res["neck_My"][n].append(-spr.getStiffness() * (q.getValue(state) - spr.getRestLength()) - spr.getViscosity() * q.getSpeedValue(state))
        for n in names:
            for g in BODY_SPHERES:
                res["contact"][n][g].append(0.0)
        for f, a, ga, b, gb in pair_forces:
            v = f.getRecordValues(state)
            mag = np.sqrt(v.get(0) ** 2 + v.get(1) ** 2 + v.get(2) ** 2)
            if mag > 0:
                res["contact"][a][ga][-1] += mag
                res["contact"][b][gb][-1] += mag
        for n in names:
            for j, jt in joints[n].items():
                F = jt.calcReactionOnChildExpressedInGround(state).get(1)
                res["joint"][n][j].append(np.linalg.norm([F.get(i) for i in range(3)]))
        res["t"].append(t)
    if save:
        os.makedirs(OUT, exist_ok=True)
        model.printToXML(os.path.join(OUT, f"tackle3d{tag}.osim"))
        write_with_approach(manager.getStatesTable(), people, tag)
    arr = lambda d: {k: arr(v) for k, v in d.items()} if isinstance(d, dict) else np.array(d)  # noqa: E731
    return model, people, arr(res)


def summary(people, res, window=0.3):
    """One row per person: inputs + peaks in the first `window` s (the hit). Forces in N and x body weight."""
    t = res["t"]
    hit = t <= window
    rows = []
    for n, role, p, heading in people:
        others = [q for m, r, q, _ in people if m != n]
        bw = p["mass"] * 9.81
        row = dict(person=n, role=role, technique=p.get("technique") or "free", head_pos=p.get("head_pos", "front"), angle=p.get("angle", 0.0), contact_angle=p.get("contact_angle", np.nan),
                   closing_speed=p.get("closing_speed", np.nan), height=p["H"], mass=p["mass"], speed=p["speed"],
                   lean=TECHNIQUES.get(p.get("technique"), p).get("lean", np.nan), arms=TECHNIQUES.get(p.get("technique"), p).get("arms", np.nan), delay=p.get("delay", 0.0), n_tacklers=len(people) - 1,
                   opp_mass=sum(q["mass"] for q in others), opp_speed_max=max(q["speed"] for q in others),
                   head_g=res["head_g"][n][hit].max(), head_rad_s2=res["head_rad"][n][hit].max(),
                   hic15=T2.hic(t[hit], res["head_g"][n][hit]))
        tot = sum(res["contact"][n][g] for g in BODY_SPHERES)
        row["contact_total_N"] = tot[hit].max()
        for reg, gs in REGIONS.items():
            row[f"contact_{reg}_N"] = sum(res["contact"][n][g] for g in gs)[hit].max()
        for j in JOINTS:
            row[f"{j}_xBW"] = res["joint"][n][j][hit].max() / bw
        row.update(head_criteria(res["head_w"][n][hit], res["neck_Fz"][n][hit], res["neck_My"][n][hit]))
        rows.append(row)
    return rows


def head_criteria(w, Fz, My):
    """w: (n, 3) head angular velocity on BrIC axes (rad/s); Fz: neck axial force (+ compression, N); My: neck
    flexion(+)/extension(-) moment (Nm). Returns peak values, BrIC and Nij (max over time of the matching quadrant)."""
    w, Fz, My = np.asarray(w, float).reshape(-1, 3), np.asarray(Fz, float), np.asarray(My, float)
    peak = np.abs(w).max(axis=0)
    bric = float(np.sqrt(sum((peak[i] / BRIC_C[k]) ** 2 for i, k in enumerate("xyz"))))
    nij = np.abs(Fz) / np.where(Fz >= 0, NIJ_C["compression"], NIJ_C["tension"]) + \
        np.abs(My) / np.where(My >= 0, NIJ_C["flexion"], NIJ_C["extension"])
    return dict(head_w_peak=float(np.linalg.norm(w, axis=1).max()), bric=bric, neck_nij=float(nij.max()),
                neck_tension_N=float(max(0.0, -Fz.min())), neck_compression_N=float(max(0.0, Fz.max())),
                neck_flexion_Nm=float(max(0.0, My.max())), neck_extension_Nm=float(max(0.0, -My.min())))


def _check_head_criteria():
    """Hand-made cases: one axis at its critical value -> BrIC 1; tension / extension at the intercept -> Nij 1."""
    assert np.isclose(head_criteria([[66.25, 0, 0]], [0.0], [0.0])["bric"], 1.0)
    assert np.isclose(head_criteria([[0, 0, 42.87]], [0.0], [0.0])["bric"], 1.0)
    assert np.isclose(head_criteria([[0, 0, 0]], [-6806.0], [0.0])["neck_nij"], 1.0)
    r = head_criteria([[0, 0, 0], [0, 0, 0]], [3080.0, 0.0], [0.0, -67.5])   # half compression, then half extension
    assert np.isclose(r["neck_nij"], 0.5) and r["neck_extension_Nm"] == 67.5 and r["neck_compression_N"] == 3080.0
    print("head/neck criteria self-check ok")


def plot_loads(people, res, path, window=0.3):
    """Peak contact force per body region (who got hit where) + contact force over time, per person."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary(people, res, window)
    regs = list(REGIONS)
    colors = {"carrier": "#d03b3b", "tackler": "#2f6fbf"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    w = 0.8 / len(rows)
    for k, (row, (n, role, *_)) in enumerate(zip(rows, people)):
        vals = [row[f"contact_{r}_N"] / 1000 for r in regs]
        x = np.arange(len(regs)) + (k - (len(rows) - 1) / 2) * w
        a1.bar(x, vals, w * 0.9, color=colors[role], alpha=1 if k < 2 else 0.6, label=f"{n} ({role})")
    a1.set_xticks(range(len(regs)))
    a1.set_xticklabels([r.replace("_", "/") for r in regs])
    a1.set_ylabel("peak contact force (kN)")
    a1.set_title(f"where each player was hit (first {window} s)")
    a1.legend(frameon=False)
    tot = sum(res["contact"][people[0][0]][g] for g in BODY_SPHERES) / 1000   # carrier total = sum of all tacklers on it
    a2.plot(res["t"], tot, color="0.2", lw=2)
    a2.set_xlabel("time after first contact (s)")
    a2.set_ylabel("contact force on the carrier (kN)")
    a2.set_title("contact force over time")
    a2.axvspan(0, window, color="0.92", zorder=0)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="0.9")
    fig.text(0.01, 0.01, "Contact stiffness not calibrated: compare parts and cases, do not quote absolute kN.", fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=120)
    return path


def write_with_approach(sim, people, tag=""):
    """APPROACH s of constant-velocity slide + the simulation, so the GUI/GIF shows players running in."""
    labels = list(sim.getColumnLabels())
    out = osim.TimeSeriesTable()
    out.setColumnLabels(sim.getColumnLabels())
    out.addTableMetaDataString("inDegrees", "no")
    first = sim.getRowAtIndex(0)
    vel = {}
    for n, _, p, heading in people:
        h = np.radians(heading)
        vel[labels.index(f"/jointset/{n}_base/{n}_base_tx/value")] = p["speed"] * np.cos(h)
        vel[labels.index(f"/jointset/{n}_base/{n}_base_tz/value")] = -p["speed"] * np.sin(h)
    for t in np.arange(0, APPROACH, 0.01):
        row = osim.RowVector(first)
        for i, v in vel.items():
            row[i] = first[i] + v * (t - APPROACH)
        out.appendRow(t, row)
    times = sim.getIndependentColumn()
    for k in range(sim.getNumRows()):
        out.appendRow(APPROACH + times[k], sim.getRowAtIndex(k))
    osim.STOFileAdapter.write(out, os.path.join(OUT, f"tackle3d{tag}_states.sto"))




def animate(model, people, path, fps=25, slow=4, tag=""):
    """Side view (x-y) and top view (x-z) stick figures from the written .sto. Contact part in `slow`x slow motion."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    from rugby_field import lines

    table = osim.TimeSeriesTable(os.path.join(OUT, f"tackle3d{tag}_states.sto"))
    labels = list(table.getColumnLabels())
    times = np.array(table.getIndependentColumn())
    state = model.initSystem()
    coords = [(labels.index(f"{c.getAbsolutePathString()}/value"), c) for c in model.getCoordinateSet()]
    bodies = model.getBodySet()
    H = {n: p["H"] for n, _, p, _ in people}

    def chains(n):
        h = H[n]
        L = {s: f * h for s, (_, f) in SEG.items()}
        sh = lambda s: ("upper", (0, SHOULDER_H * h, s * SHOULDER_W * h))  # noqa: E731
        hp = lambda s: ("upper", (0, 0, s * HIP_W * h))  # noqa: E731
        out = [[("upper", (0, 0, 0)), ("upper", (0, L["upper"], 0)), ("head", (0, L["head"], 0))]]
        for side, s in (("_r", 1), ("_l", -1)):
            out.append([hp(s), ("thigh" + side, (0, -L["thigh"], 0)), ("shank" + side, (0, -L["shank"], 0)),
                        ("foot" + side, (0.75 * L["foot"], -ANKLE_H * h, 0))])
            out.append([sh(s), ("uarm" + side, (0, -L["uarm"], 0)), ("farm" + side, (0, -L["farm"], 0))])
        return out

    def frame(row):
        for i, c in coords:
            c.setValue(state, row[i], False)
        model.realizePosition(state)
        res = {}
        for n, *_ in people:
            res[n] = [np.array([[bodies.get(f"{n}_{b}").findStationLocationInGround(state, osim.Vec3(*x)).get(k) for k in range(3)]
                                for b, x in ch]) for ch in chains(n)]
        return res

    # frame times: run-up real time, contact + fall slowed down
    ts, t = [], times[0]
    while t <= times[-1]:
        ts.append(t)
        t += (1 / fps) / (slow if t >= APPROACH - 0.05 else 1)
    idx = [int(np.searchsorted(times, x)) for x in ts if np.searchsorted(times, x) < len(times)]
    frames = [frame(table.getRowAtIndex(i).to_numpy()) for i in idx]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.2, 1]})
    for nm, x, z, hx, hz in lines():
        a2.add_patch(plt.Rectangle((x - hx, CENTER_Z + z - hz), 2 * hx, 2 * hz, color="white", zorder=1))
    a2.set_facecolor("#3a8c3a")
    a1.axhline(0, color="#3a8c3a", lw=4)
    allp = np.concatenate([np.concatenate(f[n]) for f in frames for n in f])
    cx, cz = allp[:, 0].mean(), allp[:, 2].mean()
    span = max(np.ptp(allp[:, 0]), np.ptp(allp[:, 2]), 3) / 2 + 0.5
    a1.set_xlim(cx - span, cx + span); a1.set_ylim(-0.1, 2.3); a1.set_aspect("equal")
    a2.set_xlim(cx - span, cx + span); a2.set_ylim(cz - span, cz + span); a2.set_aspect("equal")
    a1.set_title("side view (x up the pitch)"); a2.set_title("top view (red = ball carrier)")
    a1.set_xlabel("x (m)"); a1.set_ylabel("height (m)"); a2.set_xlabel("x (m)"); a2.set_ylabel("z (m)")
    colors = {n: ("tab:red" if role == "carrier" else "tab:blue") for n, role, *_ in people}
    art = {n: ([a1.plot([], [], "-o", color=colors[n], lw=3, ms=3)[0] for _ in range(5)],
               [a2.plot([], [], "-o", color=colors[n], lw=3, ms=3, zorder=3)[0] for _ in range(5)]) for n, *_ in people}
    label = a1.text(0.02, 0.95, "", transform=a1.transAxes)
    fig.tight_layout()

    def draw(k):
        out = [label]
        for n, (side, top) in art.items():
            for ln, ch in zip(side, frames[k][n]):
                ln.set_data(ch[:, 0], ch[:, 1])
            for ln, ch in zip(top, frames[k][n]):
                ln.set_data(ch[:, 0], ch[:, 2])
            out += side + top
        t = times[idx[k]] - APPROACH
        label.set_text(f"t = {t:+.2f} s" + ("  (slow x%d)" % slow if t >= -0.05 else "  run-up"))
        return out

    FuncAnimation(fig, draw, frames=len(frames)).save(path, writer=PillowWriter(fps=fps))
    return path


def main():
    import time

    import pandas as pd
    t0 = time.time()
    model, people, res = run()
    print(f"simulated {DURATION} s in {time.time() - t0:.0f} s")
    for n, role, p, heading in people:
        mass = sum(model.getBodySet().get(f"{n}_{s}{side}").getMass() for s in SEG for side in (("_r", "_l") if s in LIMBS else ("",)))
        assert abs(mass - p["mass"]) < 1e-6, (n, mass)   # segment fractions sum to body mass
    df = pd.DataFrame(summary(people, res))
    df.to_csv(os.path.join(OUT, "tackle3d_summary.csv"), index=False)
    print(df.set_index("person")[["head_g", "head_rad_s2", "hic15", "contact_total_N"] + [f"contact_{r}_N" for r in REGIONS]].round(1).T)
    print("saved", plot_loads(people, res, os.path.join(OUT, "tackle3d_loads.png")))
    print("saved", animate(model, people, os.path.join(OUT, "tackle3d.gif")))


if __name__ == "__main__":
    _check_head_criteria() if sys.argv[1:2] == ["--check"] else main()
