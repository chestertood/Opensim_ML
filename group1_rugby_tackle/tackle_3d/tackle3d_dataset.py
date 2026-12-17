"""Many random 3D tackles (tackle_3d.py rag-doll) -> outputs/tackle3d_dataset_<k>.csv, one row per person per tackle.

Inputs  : technique + angle of each tackler (0-360), number of tacklers, height, mass, speed, trunk lean, arm angle of everyone
Outputs : peak head g, head rad/s2, HIC15, contact force per body region (N), joint load (x body weight) per joint
Window  : first WINDOW s after first contact (the hit). Falling to the ground is NOT included (set WINDOW = 1.5).
Run:  แก้กล่อง "ปรับตรงนี้" ข้างล่าง แล้วกด Run (หรือ python tackle3d_dataset.py)
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import tackle_3d as T

# ========================= ปรับตรงนี้ แล้วกด Run =========================
N = 10000             # จำนวนการชน (12 = ทดสอบ, 2000 = ชุดจริง, 10000 = ตาม learning curve 2026-12-17)
SEED = 4            # เลขสุ่ม: เปลี่ยนทุกชุดใหม่
WORKERS = 16          # จำนวน CPU core
N_TACKLERS = (1, 3)    # จำนวนคนเข้าชน (ต่ำสุด, สูงสุด) เช่น (1, 3)
HEAD_POS = ("front", "beside")   # ตำแหน่งหัวของคนเข้าชน สุ่มต่อคน: front = หัวอยู่หน้าคนถือบอล (ผิดท่า), beside = หัวอยู่ข้าง (ถูกท่า)
TECHNIQUES = ("free", "upright", "shoulder", "dive", "dive_chest")   # ท่าเข้าชน สุ่มต่อคน (free = สุ่ม lean/arms)
ANGLE = (0, 360)       # ทิศที่คนเข้าชนมา องศา: 0 หน้า, 90 ซ้ายของคนถือบอล, 180 หลัง, 270 ขวา
DELAY = (0.0, 0.15)    # คนที่ 2-3 มาถึงช้ากว่าคนแรก (s)
HEIGHT = (1.65, 1.95)  # ส่วนสูง m (ทุกคน)
BMI = (22, 32)         # BMI -> น้ำหนัก
TACKLER = dict(speed=(2, 7), lean=(0, 45), arms=(0, 90))
CARRIER = dict(speed=(1, 8), lean=(0, 20), arms=(0, 60))
WINDOW = 0.3           # s หลังชนที่จำลอง (0.3 = เฉพาะการชน)
CARRIER_ONLY = True    # True = เก็บเฉพาะแถวของคนถือบอล (1 แถวต่อ 1 การชน), False = เก็บทุกคน
# =====================================================================


def person(rng, r):
    h = rng.uniform(*HEIGHT)
    return dict(H=h, mass=rng.uniform(*BMI) * h ** 2, speed=rng.uniform(*r["speed"]),
                lean=rng.uniform(*r["lean"]), arms=rng.uniform(*r["arms"]))


def cases(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        c = person(rng, CARRIER)
        k = int(rng.integers(N_TACKLERS[0], N_TACKLERS[1] + 1))
        ts = [dict(person(rng, TACKLER), technique=str(rng.choice(TECHNIQUES)), head_pos=str(rng.choice(HEAD_POS)), angle=rng.uniform(*ANGLE), delay=0.0 if j == 0 else rng.uniform(*DELAY)) for j in range(k)]
        out.append(dict(case=i, carrier=c, tacklers=ts))
    return out


def simulate(c):
    T.DURATION = WINDOW
    t0 = time.time()
    try:
        _, people, res = T.run(save=False, carrier=c["carrier"], tacklers=c["tacklers"])
    except Exception as e:  # recorded, not fatal
        return [dict(case=c["case"], error=str(e)[:200])]
    rows = T.summary(people, res, WINDOW)
    if CARRIER_ONLY:
        # 1 row per tackle = the carrier; each tackler's parameters go into t1_*, t2_*, t3_* columns (always all slots, so the CSV columns stay aligned)
        keys = ("technique", "head_pos", "angle", "contact_angle", "closing_speed", "height", "mass", "speed", "lean", "arms", "delay")
        tk = [r for r in rows if r["role"] == "tackler"]
        rows = [r for r in rows if r["role"] == "carrier"]
        for r in rows:
            for k in ("contact_angle", "closing_speed", "angle", "delay", "head_pos"):   # meaningless for the carrier
                r.pop(k, None)
            for j in range(N_TACKLERS[1]):
                for k in keys:
                    r[f"t{j + 1}_{k}"] = tk[j][k] if j < len(tk) else np.nan
    for r in rows:
        r.update(case=c["case"], sim_s=time.time() - t0, no_contact=bool(r["contact_total_N"] <= 0))
    return rows


def next_csv():
    i = 1
    while os.path.exists(os.path.join(T.OUT, f"tackle3d_dataset_{i}.csv")):
        i += 1
    return os.path.join(T.OUT, f"tackle3d_dataset_{i}.csv")


def main():
    os.makedirs(T.OUT, exist_ok=True)
    todo, csv = cases(N, SEED), next_csv()
    print(f"{len(todo)} cases -> {csv}")
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for k, rows in enumerate(pool.imap_unordered(simulate, todo), 1):
            pd.DataFrame(rows).to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)
            el = time.time() - t0
            print(f"{k}/{len(todo)}  {el / 60:.1f} min, ~{el / k * (len(todo) - k) / 60:.0f} min left", flush=True)
    df = pd.read_csv(csv)
    ok = df[df["error"].isna()] if "error" in df else df
    assert len(ok), "no case finished"
    n0 = int((ok["contact_total_N"] <= 0).sum())
    if n0:   # e.g. a slow single tackler that never reaches the carrier inside WINDOW: kept in the CSV, flagged by no_contact
        print(f"WARNING: {n0} case(s) without player-player contact (no_contact = True), filter them out before ML")
    print(f"rows {len(df)}, failed cases {df['case'].nunique() - ok['case'].nunique()}, median {ok['sim_s'].median():.0f} s/case")
    print(ok.groupby("role")[["head_g", "hic15", "contact_total_N", "neck_xBW", "shoulder_r_xBW"]].median().round(1))


if __name__ == "__main__":
    main()
