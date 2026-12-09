"""Simple example (group 1): from body + approach of both players, predict how hard the head is hit in a tackle.
Run: แก้กล่อง "ปรับตรงนี้" ข้างล่าง แล้วกด Run  (reads an outputs/tackle_dataset*.csv from tackle_dataset.py)
Random forest, 80/20 train/test split grouped by tackle.
The model learns the simulator (rag-doll, BODY_K not calibrated), so numbers are sim risk, not real injury.
Writes outputs/example_ml.png.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

# ========================= ปรับตรงนี้ แล้วกด Run =========================
DATA = "tackle_dataset.csv"   # ไฟล์ dataset ใน outputs/ เช่น "tackle_dataset_1.csv"
TARGET = "head_g"             # สิ่งที่จะทำนาย: head_g, hic15, trunk_g, contact_kN,
                              #   neck_xBW, shoulder_xBW, elbow_xBW, hip_xBW, knee_xBW, ankle_xBW
N_CASES = None                # ใช้กี่การชน: None = ทั้งหมด, หรือ 100 / 250 / 500 / 1000 (ดู learning curve)
SPLIT_SEED = 0                # เลขสุ่มแบ่ง train/test: ลอง 0-4 แล้วรายงาน R2 เป็น mean +- SD
# =====================================================================

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
X_COLS = ["height", "mass", "speed", "lean", "arms", "opp_height", "opp_mass", "opp_speed", "opp_lean", "opp_arms"]

d = pd.read_csv(os.path.join(OUT, DATA))
d = d.dropna(subset=[TARGET])                  # failed sims (error column) have no results
if N_CASES:
    d = d[d["case"].isin(sorted(d["case"].unique())[:N_CASES])]
d["is_carrier"] = (d["role"] == "carrier").astype(int)
X, y = d[X_COLS + ["is_carrier"]], d[TARGET]
# both rows of one tackle go to the same side, else the test set leaks the twin row
tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=SPLIT_SEED).split(X, y, groups=d["case"]))

rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1).fit(X.iloc[tr], y.iloc[tr])
pred = rf.predict(X.iloc[te])
print(f"{DATA}, {d['case'].nunique()} tackles, split seed {SPLIT_SEED}")
print(f"{TARGET}: test R2 = {r2_score(y.iloc[te], pred):.2f}, MAE = {mean_absolute_error(y.iloc[te], pred):.2f} "
      f"(range {y.min():.1f}-{y.max():.1f}, same unit as {TARGET})")
print("most important inputs:")
print(pd.Series(rf.feature_importances_, X.columns).sort_values(ascending=False).head(5).round(2).to_string())

new = pd.DataFrame([dict(height=1.80, mass=90, speed=4.0, lean=10, arms=30, opp_height=1.85, opp_mass=105,
                         opp_speed=5.0, opp_lean=20, opp_arms=10, is_carrier=1)])
print(f"new case: 90 kg carrier at 4 m/s hit by 105 kg tackler at 5 m/s -> predicted {TARGET} {rf.predict(new)[0]:.2f}")

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(y.iloc[te], pred, s=6, alpha=0.5)
lim = [y.min(), y.max()]
ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel(f"simulated {TARGET}")
ax.set_ylabel(f"predicted {TARGET}")
ax.set_title("tackle: ML vs simulation (test set)")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "example_ml.png"), dpi=110)
print("saved outputs/example_ml.png")
