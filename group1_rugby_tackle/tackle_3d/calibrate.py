"""Calibrate the person-person contact (BODY_K, BODY_C, SPHERE_SCALE in tackle_3d.py) against a measured tackle.

BENCHMARK (fit): Seminati, Cazzola, Preatoni & Trewartha (2015) "Evaluation of tackling biomechanics in rugby: video
incident analysis and experimental set up", ISBS 2015 conference proceedings (https://isbs2015.sciencesconf.org/59133/Seminati.pdf).
  - 50 kg punch bag (sand + rags) pulled through a pulley into a tackler who stands still, waiting for the impact.
  - bag speed at contact 4.06 +- 0.16 m/s
  - peak force on the bag 1.96 +- 0.26 kN, on the tackler's shoulders 1.78 +- 0.35 kN (Tekscan pressure sensors)
  - peak bag acceleration 8.80 +- 0.60 g (IMU)
  NOTE: 50 kg x 8.8 g = 4.3 kN, about twice the pressure-sensor force. The paper does not explain this; pressure
  sensors that cover only part of the contact area read low. FIT_ON picks which one to trust (report both).
  Contact duration is only shown in a figure, not as a number: printed here, not fitted.

CROSS-CHECKS (not fitted, use for the discussion):
  - Usman, McIntosh & Frechede (2011) J Sci Med Sport 14:547-552: active shoulder tackle on an instrumented bag,
    mean max shoulder force 1660 N (lab), 1997 N (field); 1.95-2.31 x body weight (Trewartha & Stokes 2003).
  - Seminati et al. (later studies, 45 kg bag, players tackle at full speed): ~4-5 kN, frontal dominant 5.3 +- 1.0 kN.
VALIDATION (whole tackles, after the fit): head acceleration from instrumented mouthguards in rugby union.
  Field et al. 2023, Front Sports Act Living, doi 10.3389/fspor.2023.1230202 (10 g trigger). Reference medians in
  HEAD_G_REF are from a search summary: CHECK THEM IN THE FULL TEXT before citing.

The model here: ONE tackler (tackle_3d.py rag-doll, "shoulder" pose, standing still) + a 50 kg bag on a horizontal
slider at the tackler's right-shoulder height, sliding into him at BAG_SPEED. Same contact code as the real tackles.
Score = force error in SDs + penalty for sphere overlap beyond MAX_PEN (overlap = visible "hitbox passes through").

Run:   python calibrate.py                 -> sweep GRID, outputs/calibration.csv, best values printed
       python calibrate.py --one K C S     -> one run, prints force / accel / duration / overlap
       python calibrate.py --validate outputs/tackle3d_dataset_<k>.csv   -> head g of a dataset vs mouthguard data
       python calibrate.py --check-running    -> 2nd check, not fitted: tackler runs into a 45 kg bag (target ~4-5 kN)
Then copy the best BODY_K / BODY_C / SPHERE_SCALE into tackle_3d.py and rebuild the dataset (old CSVs are not comparable).
"""
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import opensim as osim
import pandas as pd

import tackle_3d as T

# ========================= ปรับตรงนี้ แล้วกด Run =========================
GRID = dict(K=(1e5, 2e5, 5e5, 1e6, 3e6),      # BODY_K: contact stiffness
            C=(0.1, 0.3, 0.6, 1.0),           # BODY_C: dissipation (s/m); high C blows up at speed (2D: C=1 -> 118 kN)
            S=(1.0, 1.25, 1.5))               # SPHERE_SCALE: sphere radius x (thicker soft tissue)
WORKERS = 6
FIT_ON = "accel"       # "accel" = bag IMU 8.8 g (= 4.3 kN) | "force" = bag pressure sensors 1.96 kN
# Why accel (sweep 2026-12-16, outputs/calibration.csv): the sim cannot match both. Fitting 1.96 kN needs K=2e5 -> bag only 3.7 g
# (measured 8.8) and 10 cm sphere overlap. Mass x IMU accel is the net force on the bag (Newton), pressure sensors that cover
# part of the contact read low (paper: 17 % gap between its own two sensor sets), and 4-5 kN matches the later Seminati bag studies.
MAX_PEN = 0.05         # m: largest sphere overlap that still looks like soft tissue, not passing through
TACKLER = dict(H=1.80, mass=85.0, speed=0.0, technique="shoulder")   # standing still (as in the benchmark)
# =====================================================================
BAG_MASS, BAG_SPEED = 50.0, 4.06           # Seminati 2015
BAG_R, BAG_LEN = 0.18, 1.2                 # m: radius / length. ponytail: typical punch bag, not given in the paper
TARGET = {"force": (1960.0, 260.0), "accel": (8.80 * 9.81 * BAG_MASS, 0.60 * 9.81 * BAG_MASS)}   # N, mean / SD
RUN_BAG_MASS = 45.0                        # kg, later Seminati tackle-simulator bag
RUN_SPEEDS = (2.0, 3.0, 4.0, 5.0, 6.0)     # m/s tackler approach speeds swept by --check-running
RUN_REF_SPEED = None                       # m/s: approach speed reported in that paper (not read yet: fill in)
HEAD_G_REF = {"carrier": 22.9, "tackler": 20.6, "all": 21.5}   # median g, CHECK (see docstring)
DURATION, DT = 0.15, 0.0005                # s: the hit only; fine sampling (contact lasts tens of ms)
BAG_SPHERES = 5
HIT_BY = ("chest", "chest_r", "chest_l", "belly", "shoulder_r", "shoulder_l", "head")   # tackler spheres the bag can touch
# ponytail: arms/hands excluded: in the benchmark the shoulder takes the hit and the arms wrap around the bag
# (wrapping is not modelled); with arms on, the outstretched hand touches the bag first.


def aim(p):
    """Bag height / side: right-shoulder height, shifted right just enough that the head passes beside the bag
    (correct technique, as in the benchmark). Needs the standing pose, so built once without the bag."""
    model = osim.Model()
    T.add_field(model)
    T.add_person(model, "t", p["H"], p["mass"], osim.Vec3(0.2, 0.4, 0.9))
    state = model.initSystem()
    T.set_pose(model, state, "t", p, 0.0)
    model.realizePosition(state)
    sh, head = T.centre(model, state, "t_shoulder_r"), T.centre(model, state, "t_head")
    z = head[2] + T.radius(model, "t_head") + BAG_R + 0.01   # +z = tackler's right
    assert z - sh[2] < T.radius(model, "t_shoulder_r") + BAG_R, "bag would miss the shoulder"
    return sh[1], z


def bag_model(K, C, S, bag_mass=BAG_MASS, bag_speed=BAG_SPEED, run_speed=0.0):
    """Tackler + bag on a slider. Returns model, state, list of bag-tackler forces."""
    T.BODY_K, T.BODY_C, T.SPHERE_SCALE = K, C, S
    p = dict(TACKLER, speed=run_speed)   # run_speed > 0: the tackler runs into a bag at rest (--check-running)
    y, z = aim(p)
    model = osim.Model()
    model.setGravity(osim.Vec3(0, -9.81, 0))
    floor = T.add_field(model)
    T.add_person(model, "t", p["H"], p["mass"], osim.Vec3(0.2, 0.4, 0.9))
    T.add_joint_forces(model, "t", p["mass"], T.posture(p))

    bag = osim.Body("bag", bag_mass, osim.Vec3(0), osim.Inertia(bag_mass * (3 * BAG_R**2 + BAG_LEN**2) / 12,
                                                                 bag_mass * BAG_R**2 / 2, bag_mass * (3 * BAG_R**2 + BAG_LEN**2) / 12))
    model.addBody(bag)
    j = osim.SliderJoint("bag_slide", model.getGround(), osim.Vec3(0, y, z), osim.Vec3(0), bag, osim.Vec3(0), osim.Vec3(0))
    j.upd_coordinates(0).setName("bag_x")
    model.addJoint(j)
    cyl = osim.Cylinder(BAG_R, BAG_LEN / 2)
    cyl.setColor(osim.Vec3(0.3, 0.3, 0.3))
    bag.attachGeometry(cyl)
    for i, y in enumerate(np.linspace(-1, 1, BAG_SPHERES) * (BAG_LEN / 2 - BAG_R)):
        model.addContactGeometry(osim.ContactSphere(BAG_R, osim.Vec3(0, y, 0), bag, f"bag_{i}"))

    for g in T.BODY_SPHERES + ("heel_r", "heel_l", "toe_r", "toe_l"):
        model.addForce(T.T2.contact_force(f"ground_t_{g}", [floor.getName(), f"t_{g}"], T.GROUND_K, T.GROUND_C, T.MU))
    hits = []
    for i in range(BAG_SPHERES):     # ponytail: bag surface gets the same K/C as the body (bag stiffness not reported)
        for g in HIT_BY:
            f = T.T2.contact_force(f"hit_{i}_{g}", [f"bag_{i}", f"t_{g}"], K, C, 0.3)
            model.addForce(f)
            hits.append((f, f"bag_{i}", f"t_{g}"))
    model.finalizeConnections()

    state = model.initSystem()
    T.set_pose(model, state, "t", p, 0.0)
    x = model.getCoordinateSet().get("bag_x")
    x.setValue(state, 2.0, False)
    pairs = [(a, b) for _, a, b in hits]
    for _ in range(20):   # slide the bag in until the closest sphere pair is GAP apart
        model.realizePosition(state)
        clear = min(gap(model, state, a, b) for a, b in pairs)
        if abs(clear - T.GAP) < 1e-4:
            break
        x.setValue(state, x.getValue(state) - (clear - T.GAP), False)
    x.setSpeedValue(state, -bag_speed)
    model.realizePosition(state)
    return model, state, [f for f, *_ in hits], pairs


def gap(model, state, a, b):
    """Surface distance between two contact spheres (negative = overlap)."""
    return np.linalg.norm(T.centre(model, state, a) - T.centre(model, state, b)) - T.radius(model, a) - T.radius(model, b)


def one(KCS, **bag):
    """Run the benchmark once. Returns dict of peak bag force, bag accel, contact time, max overlap.
    **bag goes to bag_model (bag_mass, bag_speed, run_speed) for the running check."""
    K, C, S = KCS
    t0 = time.time()
    try:
        model, state, forces, pairs = bag_model(K, C, S, **bag)
        bag_mass = bag.get("bag_mass", BAG_MASS)
        m = osim.Manager(model)
        m.setIntegratorAccuracy(T.ACCURACY)
        m.setIntegratorMaximumStepSize(2e-4)
        state.setTime(0)
        m.initialize(state)
        x = model.getCoordinateSet().get("bag_x")
        F, A, pen = [], [], 0.0
        for t in np.arange(0, DURATION + DT / 2, DT):
            if t > 0:
                state = m.integrate(t)
            model.realizeAcceleration(state)
            tot = np.zeros(3)
            for f in forces:
                v = f.getRecordValues(state)
                tot += [v.get(0), v.get(1), v.get(2)]
            F.append(np.linalg.norm(tot))
            A.append(abs(x.getAccelerationValue(state)))
            pen = max(pen, -min(gap(model, state, a, b) for a, b in pairs))
        F, A = np.array(F), np.array(A)
        on = np.flatnonzero(F > 0.05 * F.max())
        return dict(K=K, C=C, S=S, force_N=F.max(), bag_g=A.max() / 9.81, bag_force_from_accel_N=A.max() * bag_mass,
                    contact_ms=(on[-1] - on[0] + 1) * DT * 1000 if len(on) else 0.0, overlap_cm=pen * 100,
                    bag_exit_speed=-x.getSpeedValue(state), sim_s=time.time() - t0)
    except Exception as e:   # recorded, not fatal
        return dict(K=K, C=C, S=S, error=str(e)[:200])


def score(df):
    mu, sd = TARGET[FIT_ON]
    got = df["force_N"] if FIT_ON == "force" else df["bag_force_from_accel_N"]
    return (got - mu).abs() / sd + np.clip(df["overlap_cm"] / 100 - MAX_PEN, 0, None) / 0.01


def sweep():
    os.makedirs(T.OUT, exist_ok=True)
    grid = list(itertools.product(GRID["K"], GRID["C"], GRID["S"]))
    print(f"{len(grid)} runs, fit on {FIT_ON} = {TARGET[FIT_ON][0]:.0f} +- {TARGET[FIT_ON][1]:.0f} N, max overlap {MAX_PEN * 100:.0f} cm")
    with Pool(WORKERS) as pool:
        rows = []
        for k, r in enumerate(pool.imap_unordered(one, grid), 1):
            rows.append(r)
            print(f"{k}/{len(grid)}  K={r['K']:.0e} C={r['C']} S={r['S']}  "
                  + (f"F={r['force_N']:.0f} N  bag={r['bag_g']:.1f} g  {r['contact_ms']:.0f} ms  overlap={r['overlap_cm']:.1f} cm"
                     if "error" not in r else "ERROR " + r["error"]), flush=True)
    df = pd.DataFrame(rows)
    ok = df[df["error"].isna()].copy() if "error" in df else df.copy()
    ok["score"] = score(ok)
    df = df.merge(ok[["K", "C", "S", "score"]], on=["K", "C", "S"], how="left").sort_values("score")
    csv = os.path.join(T.OUT, "calibration.csv")
    df.to_csv(csv, index=False)
    print(f"\n-> {csv}\nbest 5 (score = force error in SDs + overlap penalty; < 1 = inside the measured SD):")
    print(df.head(5)[["K", "C", "S", "force_N", "bag_g", "contact_ms", "overlap_cm", "score"]].round(2).to_string(index=False))
    b = df.iloc[0]
    print(f"\npaste into tackle_3d.py:  BODY_K = {b.K:.0e}   BODY_C = {b.C}   SPHERE_SCALE = {b.S}")
    print("check: bag g measured 8.80 +- 0.60 g; Usman 2011 active tackles 1.66-2.0 kN; later Seminati bag studies 4-5 kN")


def check_running():
    """2nd, independent check (not fitted): the tackler RUNS into a 45 kg bag at rest, as in the later Seminati
    tackle-simulator studies (dominant-shoulder frontal 5.3 +- 1.0 kN; ~4-5 kN overall). Their approach speed is not
    in hand yet: sweep RUN_SPEEDS with the calibrated constants and read off which speed gives 4-5 kN, then compare
    with the speed reported in the paper (fill RUN_REF_SPEED once read)."""
    from tackle_3d import BODY_C, BODY_K, SPHERE_SCALE
    print(f"constants: BODY_K={BODY_K:.0e} BODY_C={BODY_C} SPHERE_SCALE={SPHERE_SCALE}; bag {RUN_BAG_MASS:.0f} kg at rest")
    with Pool(min(WORKERS, len(RUN_SPEEDS))) as pool:
        rows = pool.starmap(_run_one, [((BODY_K, BODY_C, SPHERE_SCALE), v) for v in RUN_SPEEDS])
    df = pd.DataFrame(rows)
    df["in_4_5kN"] = df["force_N"].between(4000, 5300)
    print(df[["run_speed", "force_N", "bag_g", "contact_ms", "overlap_cm", "in_4_5kN"]].round(2).to_string(index=False))
    df.round(3).to_csv(os.path.join(T.OUT, "calibration_running.csv"), index=False)
    if RUN_REF_SPEED is None:
        print("RUN_REF_SPEED not set: look up the approach speed in the Seminati tackle-simulator paper, then the row at that "
              "speed is the validation result (pass = force inside 5.3 +- 1.0 kN)")
    else:
        r = df.iloc[(df.run_speed - RUN_REF_SPEED).abs().argmin()]
        print(f"at {RUN_REF_SPEED} m/s: {r.force_N:.0f} N vs 5300 +- 1000 N -> {'PASS' if abs(r.force_N - 5300) <= 1000 else 'FAIL'}")


def _run_one(KCS, v):
    return dict(one(KCS, bag_mass=RUN_BAG_MASS, bag_speed=0.0, run_speed=v), run_speed=v)


def validate(csv):
    """Head g of a finished dataset vs instrumented-mouthguard medians (not used in the fit)."""
    d = pd.read_csv(csv)
    d = d[d["error"].isna()] if "error" in d else d
    print(f"{csv}: {d['case'].nunique()} tackles")
    for role in d["role"].unique():   # carrier-only datasets have no tackler rows
        q = d.loc[d["role"] == role, "head_g"].quantile([0.25, 0.5, 0.75])
        print(f"{role:8s} head g median {q[0.5]:.1f} (IQR {q[0.25]:.1f}-{q[0.75]:.1f})   mouthguard median {HEAD_G_REF[role]} g")
    print("mouthguards record only events above ~10 g; compare medians of sim rows with head_g >= 10:",
          d.loc[d["head_g"] >= 10, "head_g"].median().round(1), "vs", HEAD_G_REF["all"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        print(one(tuple(float(v) for v in sys.argv[2:5])))
    elif sys.argv[1:2] == ["--check-running"]:
        check_running()
    elif sys.argv[1:2] == ["--validate"]:
        validate(sys.argv[2])
    else:
        sweep()
