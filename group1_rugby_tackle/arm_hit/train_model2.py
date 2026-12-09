"""Model 2: arm + hit event -> per-muscle strain increase and joint loads (regression), worst muscle (classification).
Run: python train_model2.py            (needs arm_hit_v2_results.csv and ../body_composition/nhanes_adults.csv)
Targets are the DIFFERENCE between the hit run and the paired no-hit control (window 2 = to 30 ms after the pulse).
Model 1 end-to-end check: replace the true DXA arm lean mass with a prediction from a model trained WITHOUT those people.
Writes model2_results.csv, fig_importance.png. The model learns Arm26 under the assumptions in ../v2_parameter_sources.md.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
M = ["TRIlong", "TRIlat", "TRImed", "BIClong", "BICshort", "BRA"]
# ========================= ปรับตรงนี้ แล้วกด Run =========================
DATA = "arm_hit_v2_results.csv"   # dataset จาก arm_hit_v2.py เช่น "arm_hit_v2_1.csv"
SEED = 0        # เลขสุ่มแบ่ง 5-fold: ลอง 0-4 แล้วรายงาน mean +- SD
V10 = 10.0      # ตัด case ที่เส้นใยกล้ามเนื้อยืดเร็วกว่านี้ (L0/s) = เกินสรีระ (my own cut): ลอง 5 / 10 / 20
# =====================================================================

d = pd.read_csv(os.path.join(HERE, DATA))
d = d[d.status == "ok"].copy()
for m in M:
    d[f"d_{m}"] = d[f"hit_strain_w2_{m}"] - d[f"ctrl_strain_w2_{m}"]
d["d_el_force"] = d.hit_el_force - d.ctrl_el_force
d["d_sh_force"] = d.hit_sh_force - d.ctrl_sh_force
d["phi_cos"], d["phi_sin"] = np.cos(d.phi), np.sin(d.phi)
n_all = len(d)
d = d[d.hit_fiber_vel <= V10].reset_index(drop=True)
print(f"{n_all} cases, {n_all - len(d)} dropped (fibre speed > {V10} L0/s) -> {len(d)} used")

BODY = ["male", "age", "weight", "height", "fat_mass", "arm_lean"]
EVENT = ["f_peak", "contact_ms", "act", "hit_frac", "phi_cos", "phi_sin", "shoulder_q0", "elbow_q0"]
FEATS = BODY + EVENT
TARGETS = [f"d_{m}" for m in M] + ["d_el_force", "d_sh_force"]
gbm = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)
kf = KFold(5, shuffle=True, random_state=SEED)

# ---- regression: 5-fold CV, GBM vs linear ---------------------------------------------------------------
rows, oof = [], {}
for t in TARGETS:
    p = cross_val_predict(gbm(), d[FEATS], d[t], cv=kf)
    pl = cross_val_predict(LinearRegression(), d[FEATS], d[t], cv=kf)
    oof[t] = p
    rows.append(dict(target=t, mean=d[t].mean(), sd=d[t].std(), gbm_r2=r2_score(d[t], p), gbm_mae=mean_absolute_error(d[t], p),
                     lin_r2=r2_score(d[t], pl)))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(HERE, "model2_results.csv"), index=False)
pd.set_option("display.width", 200)
print("\n== per-target regression, 5-fold CV ==")
print(res.round(3).to_string(index=False))

# ---- classification: which muscle is worst ---------------------------------------------------------------
y = d.worst_muscle_w2
pc = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=SEED), d[FEATS], y, cv=kf)
maj = y.value_counts(normalize=True).iloc[0]
print(f"\n== worst-muscle classifier == accuracy {accuracy_score(y, pc):.2f} (always guess '{y.value_counts().index[0]}': {maj:.2f}), "
      f"macro-F1 {f1_score(y, pc, average='macro'):.2f}")
print(pd.crosstab(y, pc, rownames=["true"], colnames=["predicted"]).to_string())

# ---- permutation importance on a held-out split ---------------------------------------------------------
tr, te = train_test_split(np.arange(len(d)), test_size=0.25, random_state=SEED)
imp = {}
for t in TARGETS:
    mdl = gbm().fit(d.loc[tr, FEATS], d.loc[tr, t])
    r = permutation_importance(mdl, d.loc[te, FEATS], d.loc[te, t], n_repeats=5, random_state=SEED, scoring="r2")
    imp[t] = pd.Series(r.importances_mean, index=FEATS)
imp = pd.DataFrame(imp).clip(lower=0)
print("\n== permutation importance (drop in R2 when the feature is shuffled; held-out 25%) ==")
print(imp.round(3).to_string())
fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
im = ax.imshow(imp.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(TARGETS)), [t.replace("d_", "") for t in TARGETS], rotation=30)
ax.set_yticks(range(len(FEATS)), FEATS)
fig.colorbar(im, label="drop in R2 when shuffled")
ax.set_title("What drives each muscle's strain increase (Arm26 sim)", fontsize=10)
fig.savefig(os.path.join(HERE, "fig_importance.png"), dpi=110)

# ---- does muscle size matter? same model, arm_lean low vs high, everything else held --------------------------
mdl = gbm().fit(d[FEATS], d["d_BICshort"])
lo, hi = d.arm_lean.quantile(0.1), d.arm_lean.quantile(0.9)
a, b = d[FEATS].copy(), d[FEATS].copy()
a["arm_lean"], b["arm_lean"] = lo, hi
print(f"\n== counterfactual: arm_lean {lo:.1f} kg vs {hi:.1f} kg, all else unchanged (BICshort strain increase) ==")
print(f"mean predicted: {mdl.predict(a).mean():.3f} vs {mdl.predict(b).mean():.3f}")
print("note: arm_lean also moves with weight/height in real people, so this is a model counterfactual, not a population comparison")

# ---- end-to-end: Model 1 prediction instead of the true DXA arm lean -------------------------------------
nh = pd.read_csv(os.path.join(HERE, "..", "body_composition", "nhanes_adults.csv"))
picked = nh.sample(2000, random_state=SEED).index                      # same draw as arm_hit_v2.sample(seed=0)
m1_train = nh.drop(index=picked)
m1 = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED).fit(
    m1_train[["male", "age", "weight", "height"]], m1_train["arm_lean"])
people = nh.loc[picked].reset_index(drop=True)
people["arm_lean_hat"] = m1.predict(people[["male", "age", "weight", "height"]])
# match the cases kept in d by their person columns (d came from the same 2000 draw; case order is preserved)
full = pd.read_csv(os.path.join(HERE, DATA))
hat = people.loc[full.case.values, "arm_lean_hat"].values
keep = (full.status == "ok").values
full_ok = full[keep].reset_index(drop=True)
hat = hat[keep]
mask = (full_ok.hit_fiber_vel <= V10).values
d["arm_lean_hat"] = hat[mask]
print(f"\n== end-to-end: Model 1 error on these people: MAE {mean_absolute_error(d.arm_lean, d.arm_lean_hat):.2f} kg "
      f"({100 * mean_absolute_error(d.arm_lean, d.arm_lean_hat) / d.arm_lean.mean():.0f}% of mean arm lean) ==")
e2e = []
for t in TARGETS:
    p_true, p_hat = np.zeros(len(d)), np.zeros(len(d))
    for trn, tst in kf.split(d):
        mdl = gbm().fit(d.loc[trn, FEATS], d.loc[trn, t])
        p_true[tst] = mdl.predict(d.loc[tst, FEATS])
        x = d.loc[tst, FEATS].copy()
        x["arm_lean"] = d.loc[tst, "arm_lean_hat"]
        p_hat[tst] = mdl.predict(x)
    e2e.append(dict(target=t, r2_true_lean=r2_score(d[t], p_true), r2_model1_lean=r2_score(d[t], p_hat),
                    mean_abs_change_in_prediction=np.abs(p_hat - p_true).mean()))
print(pd.DataFrame(e2e).round(3).to_string(index=False))
