"""Many random tackles (tackle_2person.py model) -> outputs/tackle_dataset.csv, one row per person per tackle.

Inputs  : own + opponent height, mass, speed, trunk lean, arm angle, role (tackler / carrier)
Outputs : peak head g, HIC15, trunk g, joint load (x body weight) at neck/shoulder/elbow/hip/knee/ankle, contact force
Window  : first COLLISION s after contact only (the hit). Falling to the ground is NOT included:
          ponytail: set DURATION_SIM = 6.0 to include falls (~10x slower per case).
Run:  แก้กล่อง "ปรับตรงนี้" ข้างล่าง แล้วกด Run (หรือ python tackle_dataset.py)
      each run -> new outputs/tackle_dataset_<k>.csv
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import tackle_2person as T

# ========================= ปรับตรงนี้ แล้วกด Run =========================
N = 2000                 # จำนวนการชน (ได้ 2 แถว/การชน), 2000 ~ 24 นาทีบน 6 core
SEED = 1                 # เลขสุ่ม: เปลี่ยนทุกชุดใหม่ (เลขเดิม + ช่วงเดิม = ข้อมูลเดิมเป๊ะ)
WORKERS = 6              # จำนวน CPU core ที่ใช้ (เครื่องช้าใส่ 2-4)
# ช่วงสุ่ม (ต่ำสุด, สูงสุด). อยากตรึงค่า ใส่ 2 ตัวเท่ากัน เช่น (30, 30)
HEIGHT = (1.55, 2.00)    # ส่วนสูง m (ทั้ง 2 คน)
BMI = (19, 32)           # BMI -> น้ำหนัก = BMI x ส่วนสูง^2 (ทั้ง 2 คน)
TACKLER = dict(speed=(1, 7), lean=(0, 45), arms=(0, 90))   # คนเข้าชน: ความเร็ว m/s, ลำตัวเอนหน้า องศา, ยกแขนไปหน้า องศา
CARRIER = dict(speed=(1, 8), lean=(0, 20), arms=(0, 60))   # คนถือบอล (วิ่งสวน)
DURATION_SIM = T.COLLISION   # 0.3 s = เฉพาะการชน; ใส่ 6.0 = รวมล้มลงพื้น (ช้าลง ~10 เท่า)
# =====================================================================
ACCURACY = 1e-3       # do not change: 1e-5 -> 1e-3 same results on test cases, high-speed case 448 s -> 4 s


def next_csv():
    """outputs/tackle_dataset_1.csv, _2, ...: first unused number, so every run writes its own new file."""
    i = 1
    while os.path.exists(os.path.join(T.OUT, f"tackle_dataset_{i}.csv")):
        i += 1
    return os.path.join(T.OUT, f"tackle_dataset_{i}.csv")


def sample(rng):
    """One person's body: height and BMI drawn from HEIGHT / BMI."""
    h = rng.uniform(*HEIGHT)
    m = rng.uniform(*BMI) * h**2
    return h, m


def approach(rng, r):
    """Speed, lean, arms drawn from one role's ranges (same draw order as before, so old SEEDs reproduce)."""
    return rng.uniform(*r["speed"]), rng.uniform(*r["lean"]), rng.uniform(*r["arms"])


def cases(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        (h1, m1), (h2, m2) = sample(rng), sample(rng)
        v1, lean1, arms1 = approach(rng, TACKLER)
        v2, lean2, arms2 = approach(rng, CARRIER)
        out.append(dict(case=i, p1=("p1", h1, m1, v1, lean1, arms1),
                        p2=("p2", h2, m2, -v2, lean2, arms2)))   # minus: carrier runs the other way
    return out


def simulate(c):
    T.PEOPLE = [c["p1"], c["p2"]]
    T.DURATION, T.ACCURACY = DURATION_SIM, ACCURACY
    try:
        model, setup, t, F, acc_g, jload, rec = T.run(save=False)
    except Exception as e:  # a case that fails to build/integrate is recorded, not fatal
        return [dict(case=c["case"], error=str(e)[:200])]
    rows = []
    for i, (me, opp) in enumerate(((c["p1"], c["p2"]), (c["p2"], c["p1"]))):
        n, h, m, v, lean, arms = me
        _, h_o, m_o, v_o, lean_o, arms_o = opp
        head = acc_g[f"{n}_head"]
        row = dict(case=c["case"], role="tackler" if i == 0 else "carrier",
                   height=h, mass=m, speed=abs(v), lean=lean, arms=arms,
                   opp_height=h_o, opp_mass=m_o, opp_speed=abs(v_o), opp_lean=lean_o, opp_arms=arms_o,
                   closing_speed=abs(v) + abs(v_o),
                   contact_kN=F.max() / 1000, head_g=head.max(), hic15=T.hic(t, head), trunk_g=acc_g[f"{n}_upper"].max())
        bw = m * 9.81
        row.update({f"{j}_xBW": jload[f"{n}_{j}"].max() / bw for j in T.JOINTS})
        rows.append(row)
    return rows


def main():
    todo = cases(N, SEED)
    CSV = next_csv()
    print(f"{len(todo)} cases to run -> {CSV}  (N={N}, SEED={SEED})")
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for k, rows in enumerate(pool.imap_unordered(simulate, todo), 1):
            pd.DataFrame(rows).to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"{k}/{len(todo)}  {el / 60:.1f} min, ~{el / k * (len(todo) - k) / 60:.0f} min left", flush=True)

    df = pd.read_csv(CSV)
    ok = df[df.get("error").isna()] if "error" in df else df
    assert len(ok) > 0 and (ok["contact_kN"] > 0).all(), "every finished case must have body-body contact"
    print(f"rows {len(df)}, failed cases {df['case'].nunique() - ok['case'].nunique()}")
    print(ok.groupby("role")[["head_g", "hic15", "neck_xBW", "shoulder_xBW", "knee_xBW"]].median().round(2))


if __name__ == "__main__":
    main()
