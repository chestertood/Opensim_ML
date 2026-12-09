"""v2 arm-hit generator on Arm26: virtual people sampled from real NHANES rows, per-muscle outputs, paired no-hit control.
Run: แก้กล่อง "ปรับตรงนี้" ข้างล่าง แล้วกด Run (or: python arm_hit_v2.py --n 2000 --seed 1 overrides N/SEED)
     each run -> new arm_hit_v2_<k>.csv; --out existing.csv resumes it
Every parameter's source / status is listed in ../v2_parameter_sources.md. Only referenced values are used as claims;
parameters with no reference are labelled "sweep" or "numerical" there and below.
Requires ../body_composition/nhanes_adults.csv (made by body_composition/build_model.py).
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import opensim as osim
import pandas as pd
from scipy.stats import qmc

osim.Logger.setLevelString("error")

# ========================= ปรับตรงนี้ แล้วกด Run =========================
N = 6            # จำนวน case (6 = ทดสอบ ~10 วินาที, 2000 = ชุดจริง ~8 นาที)
SEED = 0         # เลขสุ่ม: เปลี่ยนทุกชุดใหม่
WORKERS = 6      # จำนวน CPU core
# ช่วงสุ่ม (ต่ำสุด, สูงสุด). อยากตรึงค่า ใส่ 2 ตัวเท่ากัน; ที่มาของแต่ละค่าอยู่ใน ../v2_parameter_sources.md
RANGES = {
    "f_peak": (1600.0, 5300.0),     # แรงชนสูงสุด N (Usman 2011 ~1.7-2.0 kN; Seminati 2017 5.3 kN)
    "contact_ms": (95.0, 111.0),    # เวลาที่แรงกระทำ ms (review table, see sources file)
    "act": (0.05, 1.0),             # การเกร็งกล้ามเนื้อทั้ง 6 มัด 0-1. SWEEP: no amplitude data
    "hit_frac": (0.05, 0.5),        # จุดโดนชน: สัดส่วนความยาวต้นแขนนับจากไหล่. design
    "phi": (-np.pi, np.pi),         # ทิศแรง rad: 0 = ดันไปหน้า, pi/2 = ดันขึ้น. coverage
    "shoulder_q0": (0.0, 1.5),      # มุมยกไหล่ตอนเริ่ม rad. coverage sweep
    "elbow_q0": (0.1, 2.0),         # มุมงอศอกตอนเริ่ม rad. coverage sweep
}
# =====================================================================

HERE =os.path.dirname(os.path.abspath(__file__))
NHANES = os.path.join(HERE, "..", "body_composition", "nhanes_adults.csv")
OUT = "arm_hit_v2_results.csv"
DT, DURATION = 0.001, 0.25
PULSE_START, TAIL = 0.02, 0.03      # TAIL: analysis window past the pulse; three windows are stored, none is "the" answer
HUMERUS_LEN = 0.2904                # m, Arm26 r_elbow parent offset
SEG_FRAC = {"r_humerus": 0.028, "r_ulna_radius_hand": 0.022}   # Dempster/Winter: upper arm; forearm+hand
MUSCLES = ["TRIlong", "TRIlat", "TRImed", "BIClong", "BICshort", "BRA"]
K_LIMIT, D_LIMIT = 1000.0, 5.0      # numerical joint stops (no reference; keeps the arm inside its range)
# Carried rugby ball, welded to the humerus over the biceps (anterior = +x in the humerus frame: BIC path points have x>0).
# ponytail: rigid weld = ball adds mass/inertia only; no squeeze force, no contact, no cushioning. Upgrade: contact force pair.
# Size/mass are from memory (World Rugby: ~410-460 g, ~28-30 cm long, ~19 cm wide), NOT verified in this repo; see v2_parameter_sources.md.
BALL_MASS, BALL_A, BALL_B = 0.435, 0.145, 0.095   # kg, semi-long axis m, semi-short axis m (prolate spheroid, long axis along the humerus)
BALL_Y = -0.13                                     # m below the shoulder along the humerus: biceps belly, scaled by body size


def load_people():
    d = pd.read_csv(NHANES)
    d["fat_mass"] = d.weight * d.pct_fat / 100
    m = d[d.male == 1]
    ref = dict(height=m.height.median(), arm_lean=m.arm_lean.median())   # Arm26 baseline := median NHANES man (unreferenced)
    return d, ref


def sample(n, seed, ball=False):
    people, ref = load_people()
    p = people.sample(n, random_state=seed).reset_index(drop=True)
    lo, hi = np.array(list(RANGES.values())).T
    ev = pd.DataFrame(qmc.scale(qmc.LatinHypercube(d=len(RANGES), seed=seed).random(n), lo, hi), columns=list(RANGES))
    p = pd.concat([p, ev], axis=1)
    # separate RNG so the people/event draws are identical to the original v2 run; 50% of cases carry the ball
    p["ball"] = np.random.default_rng(seed + 1).integers(0, 2, n) if ball else 0
    p["s"] = p.height / ref["height"]                          # length scale
    p["f0_mult"] = (p.arm_lean / ref["arm_lean"]) / p.s        # PCSA ~ muscle volume / length (lean mass / length)
    return p


def build(p, f_peak):
    path = glob.glob(os.path.expanduser(r"~\Documents\OpenSim\*\Models\Arm26\arm26.osim"))[0]
    model = osim.Model(path)
    s0 = model.initSystem()
    ss = osim.ScaleSet()
    for b in model.getBodySet():
        sc = osim.Scale()
        sc.setSegmentName(b.getName())
        sc.setScaleFactors(osim.Vec3(float(p.s)))
        sc.setApply(True)
        ss.cloneAndAppend(sc)
    model.scale(s0, ss, False)
    for name, frac in SEG_FRAC.items():            # segment mass from body weight; inertia follows the mass ratio
        b = model.getBodySet().get(name)
        r = frac * p.weight / b.getMass()
        I = b.getInertia()
        mo, pr = I.getMoments(), I.getProducts()
        b.setMass(frac * p.weight)
        b.setInertia(osim.Inertia(osim.Vec3(mo.get(0) * r, mo.get(1) * r, mo.get(2) * r),
                                  osim.Vec3(pr.get(0) * r, pr.get(1) * r, pr.get(2) * r)))

    if int(p.get("ball", 0)):
        a, b, m = BALL_A, BALL_B, BALL_MASS
        body = osim.Body("ball", m, osim.Vec3(0), osim.Inertia(0.2 * m * (a * a + b * b), 0.4 * m * b * b, 0.2 * m * (a * a + b * b)))
        hum = model.getBodySet().get("r_humerus")
        # x: arm surface (scales with the person) + ball half-width; y: along the humerus
        weld = osim.WeldJoint("ball_weld", hum, osim.Vec3(0.02 * float(p.s) + b, BALL_Y * float(p.s), 0), osim.Vec3(0),
                              body, osim.Vec3(0), osim.Vec3(0))
        model.addBody(body)
        model.addJoint(weld)

    cs = model.getCoordinateSet()
    cs.get("r_shoulder_elev").setDefaultValue(float(p.shoulder_q0))
    cs.get("r_elbow_flex").setDefaultValue(float(p.elbow_q0))
    for c in cs:   # limits are in DEGREES for rotational coordinates
        model.addForce(osim.CoordinateLimitForce(c.getName(), np.degrees(c.getRangeMax()), K_LIMIT,
                                                 np.degrees(c.getRangeMin()), K_LIMIT, D_LIMIT, 5.0))
    # BIClong wrap over the humeral head makes the state NaN (bisected in v1); dropped, <1% path-length change
    ws = model.getMuscles().get("BIClong").getGeometryPath().updWrapSet()
    for i in reversed(range(ws.getSize())):
        if ws.get(i).getWrapObjectName() == "BIClonghh":
            ws.remove(i)

    pc = osim.PrescribedController()
    for m in model.getMuscles():
        m.set_max_isometric_force(m.get_max_isometric_force() * float(p.f0_mult))
        osim.ActivationFiberLengthMuscle.safeDownCast(m).set_default_activation(float(p.act))
        pc.addActuator(m)
        pc.prescribeControlForActuator(m.getName(), osim.Constant(float(p.act)))
    model.addController(pc)

    w = p.contact_ms / 1000
    shape = ((0, 0), (PULSE_START, 0), (PULSE_START + w / 2, 1), (PULSE_START + w, 0), (DURATION, 0))
    d = (np.cos(p.phi), np.sin(p.phi), 0.0)
    fns = []
    for di in d:
        fn = osim.PiecewiseLinearFunction()
        for t, sc in shape:
            fn.addPoint(t, sc * f_peak * di)
        fns.append(fn)
    hit = osim.PrescribedForce("hit", model.getBodySet().get("r_humerus"))
    hit.setForceIsInGlobalFrame(True)
    hit.setPointIsInGlobalFrame(False)
    hit.setForceFunctions(*fns)
    hit.setPointFunctions(osim.Constant(0.0), osim.Constant(float(-p.hit_frac * HUMERUS_LEN * p.s)), osim.Constant(0.0))
    model.addForce(hit)
    model.finalizeConnections()
    return model


def simulate(p, f_peak):
    """Peak per-muscle strain/length in three windows (to pulse end, +TAIL, full run) and joint loads in window 2."""
    model = build(p, f_peak)
    state = model.initSystem()
    model.equilibrateMuscles(state)
    mus = [model.getMuscles().get(n) for n in MUSCLES]
    sh, el = model.getJointSet().get("r_shoulder"), model.getJointSet().get("r_elbow")
    coords = list(model.getCoordinateSet())
    model.realizeDynamics(state)
    L0 = np.array([m.getNormalizedFiberLength(state) for m in mus])
    t1 = PULSE_START + p.contact_ms / 1000
    ends = [t1, t1 + TAIL, DURATION]
    strain = np.full((3, len(mus)), -np.inf)
    lmax = np.full(len(mus), -np.inf)
    fmax = np.zeros(len(mus))      # peak muscle(-tendon) force N, window 2
    j = dict(sh_force=0.0, sh_moment=0.0, el_force=0.0, el_moment=0.0, fiber_vel=0.0, rom_exceed=0.0)
    mgr = osim.Manager(model)
    mgr.setIntegratorAccuracy(1e-6)
    mgr.setIntegratorMaximumStepSize(DT / 2)
    state.setTime(0)
    mgr.initialize(state)
    for t in np.arange(DT, DURATION + DT / 2, DT):
        state = mgr.integrate(t)
        model.realizeAcceleration(state)
        L = np.array([m.getNormalizedFiberLength(state) for m in mus])
        if not np.isfinite(L).all():
            return None
        s = L / L0 - 1
        for k in range(3):
            if t <= ends[k] + 1e-9:
                strain[k] = np.maximum(strain[k], s)
        if t <= ends[1] + 1e-9:
            lmax = np.maximum(lmax, L)
            fmax = np.maximum(fmax, [m.getActuation(state) for m in mus])
            for tag, jt in (("sh", sh), ("el", el)):
                r = jt.calcReactionOnChildExpressedInGround(state)
                j[tag + "_moment"] = max(j[tag + "_moment"], np.linalg.norm(r.get(0).to_numpy()))
                j[tag + "_force"] = max(j[tag + "_force"], np.linalg.norm(r.get(1).to_numpy()))
            j["fiber_vel"] = max(j["fiber_vel"], max(m.getNormalizedFiberVelocity(state) for m in mus))   # + = lengthening
            for c in coords:
                q = c.getValue(state)
                j["rom_exceed"] = max(j["rom_exceed"], q - c.getRangeMax(), c.getRangeMin() - q)
        if not all(np.isfinite(v) for v in j.values()):
            return None
    return strain, lmax, j, fmax


def run_case(args):
    i, p = args
    row = {"case": i, **p.to_dict(), "status": "ok"}
    try:
        hit, ctrl = simulate(p, p.f_peak), simulate(p, 0.0)
        if hit is None or ctrl is None:
            row["status"] = "unstable_hit" if hit is None else "unstable_control"
            return row
        for tag, (strain, lmax, j, fmax) in (("hit", hit), ("ctrl", ctrl)):
            for k in range(3):
                for mi, mn in enumerate(MUSCLES):
                    row[f"{tag}_strain_w{k + 1}_{mn}"] = strain[k, mi]
            for mi, mn in enumerate(MUSCLES):
                row[f"{tag}_force_w2_{mn}"] = fmax[mi]
            if tag == "hit":
                for mi, mn in enumerate(MUSCLES):
                    row[f"hit_lopt_w2_{mn}"] = lmax[mi]
            row.update({f"{tag}_{k}": v for k, v in j.items()})
        d2 = hit[0][1] - ctrl[0][1]
        row["worst_muscle_w2"] = MUSCLES[int(d2.argmax())]    # muscle whose strain rises most because of the hit
        row["d_strain_w2_max"] = float(d2.max())
    except Exception as e:
        row["status"] = f"fail: {type(e).__name__}: {e}"[:200]
    return row


def next_csv():
    """arm_hit_v2_1.csv, _2, ... next to this file: first unused number, so every run writes its own new file."""
    i = 1
    while os.path.exists(os.path.join(HERE, f"arm_hit_v2_{i}.csv")):
        i += 1
    return os.path.join(HERE, f"arm_hit_v2_{i}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--ball", action="store_true", help="50%% of cases carry a rugby ball against the biceps")
    ap.add_argument("--out", default=None, help="results csv; omit -> new arm_hit_v2_<k>.csv next to this file. "
                                                 "Give an existing csv to resume it")
    a = ap.parse_args()
    OUT_ = a.out or next_csv()
    print(f"{a.n} cases -> {OUT_}  (seed={a.seed})", flush=True)
    df = sample(a.n, a.seed, a.ball)
    done = set(pd.read_csv(OUT_)["case"]) if os.path.exists(OUT_) else set()
    todo = [(i, r) for i, r in df.iterrows() if i not in done]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, row in enumerate(ex.map(run_case, todo, chunksize=1), 1):
            pd.DataFrame([row]).to_csv(OUT_, mode="a", header=not os.path.exists(OUT_), index=False)
            if k % 20 == 0 or k == len(todo):
                print(f"{k}/{len(todo)}  {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
