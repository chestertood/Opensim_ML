"""Train ML on the carrier-only tackle3d dataset: how a carrier is tackled (features) -> load he receives (targets).

Features : carrier (height, mass, speed, lean, arms) + opponents (n, total mass, max speed) + t1..t3 (technique, contact angle, closing speed, mass, ...)
Targets  : head_g, hic15, contact_total_N and contact force per region.  Values are NOT calibrated: relative comparison only.
Output   : outputs/ml/metrics.csv, outputs/ml/models/<target>.joblib, outputs/ml/pred_vs_actual.png, outputs/ml/importance_<target>.png
Run:  python train_carrier.py [dataset.csv]      (default: newest outputs/tackle3d_dataset_*.csv without _risk)
"""
import glob
import os
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ========================= ปรับตรงนี้ =========================
TARGETS = ["head_g", "hic15", "contact_total_N", "contact_thigh_knee_N", "contact_chest_N", "contact_shoulder_N", "contact_head_N"]
LOG_TARGETS = ["hic15"]        # ค่าเบ้ขวามาก เทรนบน log1p แล้วแปลงกลับ
TEST_SIZE = 0.2                # ส่วนที่กันไว้ทดสอบ (แบ่งตาม case)
SEED = 0
# =============================================================

TECH = ["upright", "shoulder", "dive", "dive_chest", "free"]


def features(d):
    X = d[["height", "mass", "speed", "lean", "arms", "n_tacklers", "opp_mass", "opp_speed_max"]].copy()
    for j in (1, 2, 3):
        for k in ("speed", "mass", "height", "lean", "arms", "delay", "closing_speed"):
            X[f"t{j}_{k}"] = d[f"t{j}_{k}"]
        a = np.radians(d[f"t{j}_contact_angle"])
        X[f"t{j}_sin"], X[f"t{j}_cos"] = np.sin(a), np.cos(a)       # มุมเป็นวงกลม 0=360
        for t in TECH:
            X[f"t{j}_is_{t}"] = (d[f"t{j}_technique"] == t).astype(float).where(d[f"t{j}_technique"].notna())
    return X.fillna(-1)                                             # ผู้แท็กเกิลที่ไม่มี = -1


def main():
    files = [f for f in sorted(glob.glob(os.path.join("outputs", "tackle3d_dataset_*.csv"))) if "_risk" not in f and "_carrier" not in f]
    src = sys.argv[1] if len(sys.argv) > 1 else files[-1]
    d = pd.read_csv(src)
    d = d[d["error"].isna()] if "error" in d else d
    d = d[d["contact_total_N"] > 0].reset_index(drop=True)          # ตัดเคสที่ไม่ชน (no_contact)
    X = features(d)
    out = os.path.join("outputs", "ml")
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    tr, te = train_test_split(np.arange(len(d)), test_size=TEST_SIZE, random_state=SEED)   # 1 แถวต่อ case จึงแบ่งตามแถวได้
    print(f"{src}: {len(d)} rows, {X.shape[1]} features, train {len(tr)} / test {len(te)}")

    models = {"RandomForest": lambda: RandomForestRegressor(400, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
              "HistGB": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)}
    rows, best = [], {}
    for t in TARGETS:
        y = d[t].to_numpy()
        yt = np.log1p(y) if t in LOG_TARGETS else y
        inv = (lambda v: np.expm1(v)) if t in LOG_TARGETS else (lambda v: v)
        for name, mk in models.items():
            cv = cross_val_predict(mk(), X.iloc[tr], yt[tr], cv=KFold(5, shuffle=True, random_state=SEED))
            m = mk().fit(X.iloc[tr], yt[tr])
            p = inv(m.predict(X.iloc[te]))
            rows.append(dict(target=t, model=name, r2_cv=round(r2_score(yt[tr], cv), 3), r2_test=round(r2_score(y[te], p), 3),
                             mae_test=round(mean_absolute_error(y[te], p), 2), median_target=round(float(np.median(y)), 2)))
            if t not in best or rows[-1]["r2_test"] > best[t][0]:
                best[t] = (rows[-1]["r2_test"], name, m, p)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "metrics.csv"), index=False)
    print(res.to_string(index=False))

    fig, ax = plt.subplots(2, 4, figsize=(17, 8))
    for a, t in zip(ax.ravel(), TARGETS):
        r2, name, m, p = best[t]
        joblib.dump(dict(model=m, features=list(X.columns), log=t in LOG_TARGETS), os.path.join(out, "models", f"{t}.joblib"))
        a.scatter(d[t].iloc[te], p, s=8, alpha=0.5)
        lim = [0, max(d[t].iloc[te].max(), p.max())]
        a.plot(lim, lim, "r--", lw=1)
        a.set_title(f"{t}\n{name}  R²(test)={r2:.2f}")
        a.set_xlabel("simulated")
        a.set_ylabel("predicted")
        imp = getattr(m, "feature_importances_", None)
        if imp is not None and t in ("head_g", "contact_total_N", "contact_thigh_knee_N"):
            top = pd.Series(imp, index=X.columns).nlargest(12)[::-1]
            f2, a2 = plt.subplots(figsize=(7, 5))
            a2.barh(top.index, top.values)
            a2.set_title(f"Top features: {t} ({name})")
            f2.tight_layout()
            f2.savefig(os.path.join(out, f"importance_{t}.png"), dpi=110)
            plt.close(f2)
    for a in ax.ravel()[len(TARGETS):]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pred_vs_actual.png"), dpi=110)
    print("saved ->", out)


if __name__ == "__main__":
    main()
