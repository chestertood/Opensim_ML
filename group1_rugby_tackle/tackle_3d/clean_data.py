"""Cleaning pipeline for the carrier-only tackle3d dataset  ->  outputs/clean/<name>_clean.csv  (+ reports).

Steps (nothing is deleted silently: every drop / flag is written to cleaning_log.txt):
 1. drop failed cases (error), cases without player-player contact (no_contact), duplicate rows, constant columns
 2. range / physics checks against the generator's settings box (rows outside the range are dropped)
 3. structural NaN (tackler 2/3 does not exist) -> has_t2 / has_t3 flags; NaN is kept, the training script fills it
 4. feature engineering: contact angle as sin/cos, technique one-hot, momentum features
 5. outlier REPORT only (robust z-score on log1p scale, |z| > Z_LIMIT). Outliers are real physics in a simulator, so they are
    flagged, not removed. Decide after looking at outlier_report.csv; winsorize on the TRAIN split only if you want to.
 6. collinearity REPORT (|r| > CORR_LIMIT) for the linear models
Target transform (log1p), imputation and scaling are done inside the model pipelines of train_models.py (fit on train only = no leakage).
Run:  python clean_data.py [dataset.csv]   (default: newest outputs/tackle3d_dataset_<k>.csv)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

# ========================= ปรับตรงนี้ =========================
TARGETS = ["head_g", "hic15", "contact_total_N", "contact_thigh_knee_N", "contact_chest_N", "contact_shoulder_N", "contact_head_N"]
Z_LIMIT = 3.5          # robust z-score (บน log1p) เกินเท่านี้ = ทำเครื่องหมายเป็น outlier
CORR_LIMIT = 0.95      # คู่ฟีเจอร์ที่สัมพันธ์กันเกินนี้ จะถูกรายงาน
# ช่วงที่ generator สุ่ม (tackle3d_dataset.py): (min, max) เผื่อขอบเล็กน้อย
RANGES = {"height": (1.65, 1.95), "speed": (1.0, 8.0), "lean": (0.0, 20.0), "arms": (0.0, 60.0), "mass": (55.0, 125.0)}
TECH = ["upright", "shoulder", "dive", "dive_chest", "free"]
N_T = 3                # จำนวนผู้แท็กเกิลสูงสุด
# =============================================================


def main():
    files = [f for f in sorted(glob.glob(os.path.join("outputs", "tackle3d_dataset_*.csv"))) if not f.endswith(("_risk.csv", "_carrier.csv"))]
    src = sys.argv[1] if len(sys.argv) > 1 else files[-1]
    d = pd.read_csv(src)
    log = [f"source: {src}", f"rows in: {len(d)}, columns in: {d.shape[1]}"]

    def drop(mask, why):
        nonlocal d
        n = int(mask.sum())
        log.append(f"[drop] {why}: {n} rows" + (f" (case {list(d.loc[mask, 'case'])[:10]})" if 0 < n <= 10 and "case" in d else ""))
        d = d[~mask].reset_index(drop=True)

    # 1. basic
    if "error" in d:
        drop(d["error"].notna(), "failed cases (error)")
        d = d.drop(columns="error")
    drop(d["contact_total_N"] <= 0, "no player-player contact")
    drop(d.duplicated(), "duplicate rows")
    const = [c for c in d.columns if d[c].nunique(dropna=False) <= 1]
    d = d.drop(columns=const)
    log.append(f"[drop] constant columns: {const}")

    # 2. range / physics checks
    for c, (lo, hi) in RANGES.items():
        if c in d:
            drop((d[c] < lo - 1e-9) | (d[c] > hi + 1e-9), f"{c} outside [{lo}, {hi}]")
    num = d.select_dtypes("number")
    force_cols = [c for c in num if c.startswith("contact_") or c.endswith("_xBW") or c in ("head_g", "head_rad_s2", "hic15")]
    drop(~np.isfinite(d[force_cols]).all(axis=1) | (d[force_cols] < 0).any(axis=1), "non-finite or negative loads")

    # 3. structural NaN
    for j in range(2, N_T + 1):
        d[f"has_t{j}"] = d[f"t{j}_technique"].notna().astype(int)
        bad = int((d[f"has_t{j}"] != (d["n_tacklers"] >= j)).sum())
        log.append(f"[check] has_t{j} consistent with n_tacklers: {'OK' if bad == 0 else f'{bad} MISMATCH'}")

    # 4. features
    for j in range(1, N_T + 1):
        a = np.radians(d[f"t{j}_contact_angle"])
        d[f"t{j}_sin"], d[f"t{j}_cos"] = np.sin(a), np.cos(a)
        for t in TECH:
            d[f"t{j}_is_{t}"] = (d[f"t{j}_technique"] == t).astype(float).where(d[f"t{j}_technique"].notna())
        d[f"t{j}_momentum"] = d[f"t{j}_mass"] * d[f"t{j}_closing_speed"]
        if f"t{j}_head_pos" in d:   # datasets from 2026-12-17 on
            d[f"t{j}_head_beside"] = (d[f"t{j}_head_pos"] == "beside").astype(float).where(d[f"t{j}_head_pos"].notna())
    d["carrier_momentum"] = d["mass"] * d["speed"]
    d["total_closing_momentum"] = d[[f"t{j}_momentum" for j in range(1, N_T + 1)]].sum(axis=1)
    log.append("[feature] added: has_t2/3, t*_sin/cos, t*_is_<technique>, t*_momentum, carrier_momentum, total_closing_momentum")

    # 5. outlier report (flag only)
    rep = []
    for c in [t for t in TARGETS if t in d] + ["neck_xBW", "knee_r_xBW"]:
        x = np.log1p(d[c])
        mad = (x - x.median()).abs().median()
        if mad == 0:
            log.append(f"[outlier] {c}: MAD = 0 (mostly zeros), skipped")
            continue
        z = 0.6745 * (x - x.median()) / mad
        m = z.abs() > Z_LIMIT
        log.append(f"[outlier] {c}: {int(m.sum())} rows flagged ({m.mean() * 100:.1f}%), max value {d[c].max():.1f}")
        rep += [dict(case=cs, column=c, value=round(v, 2), robust_z=round(zz, 2)) for cs, v, zz in zip(d.loc[m, "case"], d.loc[m, c], z[m])]
    out = os.path.join("outputs", "clean")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rep).to_csv(os.path.join(out, "outlier_report.csv"), index=False)

    # 6. collinearity report
    feats = [c for c in d.select_dtypes("number") if not c.startswith(("contact_", "risk")) and not c.endswith("_xBW") and c not in TARGETS + ["case", "sim_s", "head_rad_s2"]]
    cm = d[feats].corr().abs()
    pairs = [(a, b, round(cm.loc[a, b], 3)) for i, a in enumerate(feats) for b in feats[i + 1:] if cm.loc[a, b] > CORR_LIMIT]
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "abs_corr"]).to_csv(os.path.join(out, "corr_pairs.csv"), index=False)
    log.append(f"[collinearity] {len(pairs)} feature pairs with |r| > {CORR_LIMIT} (see corr_pairs.csv)")

    name = os.path.splitext(os.path.basename(src))[0] + "_clean.csv"
    d.to_csv(os.path.join(out, name), index=False)
    log.append(f"rows out: {len(d)}, columns out: {d.shape[1]} -> {os.path.join(out, name)}")
    open(os.path.join(out, "cleaning_log.txt"), "w", encoding="utf8").write("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
