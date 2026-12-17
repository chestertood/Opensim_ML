"""Train and compare 15 regression models (13 = hurdle, 14/15 = XGBoost/LightGBM if installed) on the cleaned carrier dataset (output of clean_data.py).

Same split / same CV / same preprocessing for every model, so the table is a fair comparison.
Preprocessing inside each pipeline (fit on train only): NaN -> 0 (has_t2/has_t3 flags tell the model the tackler is missing),
StandardScaler for models that need it, target: log1p for head_g/hic15, standardized raw value for the per-region forces (inverse applied before scoring, so R2/MAE are on the original scale).
Output: outputs/ml2/metrics_long.csv, r2_test.csv, mae_test.csv, r2_heatmap.png, models/<target>.joblib (best model per target)
Run:  python train_models.py [clean.csv]      (default: newest outputs/clean/*_clean.csv)
      python train_models.py --check          (2 s self-check of the hurdle model, no dataset needed)
      python train_models.py --learning-curve [clean.csv]   (R2 vs training-set size -> is it worth running more cases?)
Model 13 = two-stage hurdle (P(hit) x force-if-hit) for the zero-heavy region forces; trained on raw y (no target scaling).
Values are NOT calibrated (simulator forces are 2-3x higher than measured): compare models and conditions, not absolute kN.
"""
import glob
import os
import sys
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

try:   # optional (NEXT_STEPS step 3): pip install xgboost lightgbm; skipped if missing
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = LGBMRegressor = None

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ========================= ปรับตรงนี้ =========================
TARGETS = ["head_g", "hic15", "contact_total_N", "contact_thigh_knee_N", "contact_chest_N", "contact_shoulder_N", "contact_head_N"]
OPTIONAL_TARGETS = ["bric", "neck_nij"]   # ใช้เมื่อ dataset มีคอลัมน์นี้ (สร้างตั้งแต่ 2026-12-17)
LOG_TARGETS = {"head_g", "hic15"}   # เป้าหมายที่ใช้ log1p (เบ้ขวา ไม่มีศูนย์) ส่วนแรงรายส่วนมีศูนย์เยอะ ใช้ค่าดิบ
TEST_SIZE = 0.2        # แบ่งชุดทดสอบ (1 แถวต่อ case จึงแบ่งตามแถวได้)
CV = 5
SEED = 0
HIT_N = 1.0            # N: ต่ำกว่านี้ = ไม่โดนชนที่ส่วนนั้น (ใช้กับ hurdle model)
LC_SIZES = (30, 60, 100, 200, 400, 800)   # learning curve: ขนาดชุด train ที่ลอง (+ ชุด train เต็มเสมอ)
LC_MODELS = ["11 ExtraTrees", "10 HistGB"]   # โมเดลที่ใช้ทำ learning curve (เร็ว + ดีที่สุดจากผลเดิม)
LC_REPEATS = 3         # สุ่มชุดย่อยกี่ครั้งต่อขนาด (ดูความแปรปรวน)
LC_WORTH = 0.02        # R2 เพิ่มต่อการเพิ่มเคส 2 เท่า มากกว่านี้ = ควรรันเคสเพิ่ม
# =============================================================


class Hurdle(BaseEstimator, RegressorMixin):
    """Two-stage model for targets that are 0 in many cases (shoulder 35 %, head force 59 % zero):
    classifier P(hit) x regressor E[y | hit], fitted on the hit cases only. The product is the expected value
    (the MSE-optimal prediction), so it is scored with R2 like every other model."""

    def __init__(self, clf=None, reg=None, hit=HIT_N):
        self.clf, self.reg, self.hit = clf, reg, hit

    def fit(self, X, y):
        y = np.asarray(y, float)
        h = y > self.hit
        self.always_ = h.all() or not h.any()          # one class only: no classifier needed
        if not self.always_:
            self.clf_ = clone(self.clf).fit(X, h)
        self.reg_ = clone(self.reg).fit(X[h] if h.any() else X, y[h] if h.any() else y)
        return self

    def predict_proba_hit(self, X):
        return np.ones(len(X)) if self.always_ else self.clf_.predict_proba(X)[:, 1]

    def predict(self, X):
        return self.predict_proba_hit(X) * self.reg_.predict(X)


def models():
    sc = lambda m: Pipeline([("sc", StandardScaler()), ("m", m)])
    return {
        "01 LinearRegression": sc(LinearRegression()),
        "02 Ridge": sc(Ridge(alpha=10)),
        "03 Lasso": sc(Lasso(alpha=0.01, max_iter=20000)),
        "04 ElasticNet": sc(ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000)),
        "05 Poly2+Ridge": Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(2, include_bias=False)),
                                    ("sc2", StandardScaler()), ("m", Ridge(alpha=300))]),
        "06 KNN": sc(KNeighborsRegressor(10, weights="distance")),
        "07 DecisionTree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=SEED),
        "08 SVR_rbf": sc(SVR(C=3.0, epsilon=0.1)),
        "09 RandomForest": RandomForestRegressor(400, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "10 HistGB": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED),
        "11 ExtraTrees": ExtraTreesRegressor(400, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "12 MLP": sc(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=2000, random_state=SEED)),
        "13 Hurdle(ExtraTrees)": Hurdle(ExtraTreesClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1),
                                        ExtraTreesRegressor(400, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
    } | ({} if XGBRegressor is None else {
        "14 XGBoost": XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                   random_state=SEED, n_jobs=-1),
        "15 LightGBM": LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1),
    })


def feature_columns(d):
    """Numeric inputs only: drop outputs (loads, head kinematics, risk flags), ids, raw angles and string columns."""
    out = set(TARGETS) | {"head_rad_s2", "case", "sim_s", "no_contact", "any_flag", "angle", "contact_angle", "closing_speed"}
    cols = []
    for c in d.select_dtypes("number"):
        raw_angle = c.startswith("t") and c[1:2] in "123" and (c.endswith("_angle") or c.endswith("contact_angle"))
        if c in out or c.startswith(("contact_", "risk", "head_", "neck_")) or c in ("bric",) or c.endswith("_xBW") or raw_angle:
            continue
        cols.append(c)
    return cols


def use_targets(d):
    """Add the optional targets (bric, neck_nij) when this dataset has them. Module-level list: every step uses it."""
    TARGETS[:] = [t for t in dict.fromkeys(TARGETS + OPTIONAL_TARGETS) if t in d]


def make_pipe(name, est, t):
    """Imputer + model, wrapped in the target transform used for target t (fresh, unfitted copy)."""
    body = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0)), ("est", clone(est))])
    if name.startswith("13"):   # hurdle needs the raw zeros (a scaled target has no zeros)
        return body
    if t in LOG_TARGETS:
        return TransformedTargetRegressor(body, func=np.log1p, inverse_func=np.expm1)
    # raw target, standardized (log + expm1 explodes for linear models on targets that are 0 in many cases)
    return TransformedTargetRegressor(body, transformer=StandardScaler())


def learning_curve(src):
    """R2 on the SAME fixed test set vs number of training cases (random subsets of the train part, LC_REPEATS draws).
    Decision rule printed per target: R2 gain of the last doubling. > LC_WORTH -> more cases still pay off."""
    d = pd.read_csv(src)
    use_targets(d)
    feats = feature_columns(d)
    X = d[feats]
    tr, te = train_test_split(np.arange(len(d)), test_size=TEST_SIZE, random_state=SEED)
    sizes = sorted({n for n in LC_SIZES if n < len(tr)} | {len(tr)})
    print(f"{src}: test {len(te)} fixed, train sizes {sizes}, models {LC_MODELS}, {LC_REPEATS} draws each")
    rows = []
    for t in TARGETS:
        y = d[t].to_numpy()
        for name in LC_MODELS:
            for n in sizes:
                for k in range(1 if n == len(tr) else LC_REPEATS):   # the full train set has only one "draw"
                    sub = np.random.default_rng(k).choice(tr, n, replace=False)
                    p = make_pipe(name, models()[name], t).fit(X.iloc[sub], y[sub]).predict(X.iloc[te])
                    rows.append(dict(target=t, model=name, n_train=n, draw=k, r2_test=r2_score(y[te], p)))
        print(f"  {t} done", flush=True)
    r = pd.DataFrame(rows)
    out = os.path.join("outputs", "ml2")
    os.makedirs(out, exist_ok=True)
    r.round(4).to_csv(os.path.join(out, "learning_curve.csv"), index=False)
    g = r.groupby(["target", "model", "n_train"])["r2_test"].agg(["mean", "std"]).reset_index()

    fig, axes = plt.subplots(2, (len(TARGETS) + 1) // 2, figsize=(4 * ((len(TARGETS) + 1) // 2), 7), sharex=True)
    colors = ["#2a6fdb", "#e0782c", "#3a9c5b", "#8e5bd0"]   # fixed order per model
    verdict = []
    for ax, t in zip(axes.ravel(), TARGETS):
        for c, name in zip(colors, LC_MODELS):
            q = g[(g.target == t) & (g.model == name)]
            ax.errorbar(q.n_train, q["mean"], yerr=q["std"].fillna(0), color=c, lw=2, marker="o", ms=6, capsize=3, label=name)
            if len(q) >= 2:
                m, ns = q["mean"].to_numpy(), q.n_train.to_numpy()
                i = max(np.flatnonzero(ns <= ns[-1] / 2), default=len(ns) - 2)   # a full doubling back (a tiny last step amplifies noise)
                gain = (m[-1] - m[i]) / np.log2(ns[-1] / ns[i])   # R2 gain per doubling of cases
                verdict.append(dict(target=t, model=name, r2_full=m[-1], gain_per_doubling=gain, more_cases_worth=gain > LC_WORTH))
        ax.set_xscale("log", base=2)
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_ylabel("R² (test)")
    for ax in axes.ravel()[len(TARGETS):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("training cases (log2)")
    fig.suptitle("Learning curve: same test set, mean ± SD over random training subsets")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "learning_curve.png"), dpi=110)
    v = pd.DataFrame(verdict)
    v.round(4).to_csv(os.path.join(out, "learning_curve_verdict.csv"), index=False)
    print(f"\nR2 gain per doubling of cases (last step). > {LC_WORTH} = more cases still worth it:")
    print(v.round(3).to_string(index=False))
    print("saved ->", out)


def main():
    files = sorted(glob.glob(os.path.join("outputs", "clean", "*_clean.csv")))
    src = sys.argv[1] if len(sys.argv) > 1 else files[-1]
    d = pd.read_csv(src)
    use_targets(d)
    feats = feature_columns(d)
    X = d[feats]
    tr, te = train_test_split(np.arange(len(d)), test_size=TEST_SIZE, random_state=SEED)
    print(f"{src}: {len(d)} rows, {len(feats)} features, train {len(tr)} / test {len(te)}")
    out = os.path.join("outputs", "ml2")
    os.makedirs(os.path.join(out, "models"), exist_ok=True)

    rows, fitted = [], {}
    for t in TARGETS:
        y = d[t].to_numpy()
        for name, est in models().items():
            pipe = lambda: make_pipe(name, est, t)   # noqa: E731
            cv = cross_val_predict(pipe(), X.iloc[tr], y[tr], cv=KFold(CV, shuffle=True, random_state=SEED))
            m = pipe().fit(X.iloc[tr], y[tr])
            p = m.predict(X.iloc[te])
            rows.append(dict(target=t, model=name, r2_cv=r2_score(y[tr], cv), r2_test=r2_score(y[te], p),
                             mae_test=mean_absolute_error(y[te], p), rmse_test=root_mean_squared_error(y[te], p)))
            fitted[(t, name)] = m
        r = pd.DataFrame(rows)
        r = r[r.target == t].sort_values("r2_test", ascending=False)
        print(f"\n{t}  (median {np.median(y):.1f})")
        print(r[["model", "r2_cv", "r2_test", "mae_test"]].round(3).to_string(index=False))
    res = pd.DataFrame(rows).round(4)
    res.to_csv(os.path.join(out, "metrics_long.csv"), index=False)
    r2 = res.pivot(index="model", columns="target", values="r2_test")[TARGETS]
    r2.to_csv(os.path.join(out, "r2_test.csv"))
    res.pivot(index="model", columns="target", values="mae_test")[TARGETS].to_csv(os.path.join(out, "mae_test.csv"))

    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(r2.clip(lower=-0.2).to_numpy(), cmap="viridis", vmin=-0.2, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(TARGETS)), TARGETS, rotation=30, ha="right")
    ax.set_yticks(range(len(r2)), r2.index)
    for i in range(len(r2)):
        for j in range(len(TARGETS)):
            ax.text(j, i, f"{r2.iat[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(im, label="R² (test)")
    ax.set_title("R² on the held-out test set (log1p target, original-scale score)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "r2_heatmap.png"), dpi=110)

    for t in TARGETS:   # keep the best model per target (chosen by CV score, not by the test score)
        best = res[res.target == t].sort_values("r2_cv", ascending=False).iloc[0]["model"]
        joblib.dump(dict(model=fitted[(t, best)], features=feats, name=best), os.path.join(out, "models", f"{t}.joblib"))
    print("\nbest model per target (by CV):")
    print(res.loc[res.groupby("target")["r2_cv"].idxmax(), ["target", "model", "r2_cv", "r2_test"]].set_index("target").loc[TARGETS].to_string())
    print("saved ->", out)


def _check_hurdle():
    """Tiny self-check: y = 0 for x < 0, else 10 + x -> hurdle R2 > 0.85, zero cases predicted < 10 % of a hit."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (600, 2))
    y = np.where(X[:, 0] < 0, 0.0, 10 + X[:, 0])
    m = models()["13 Hurdle(ExtraTrees)"].fit(X[:400], y[:400])
    p = m.predict(X[400:])
    assert r2_score(y[400:], p) > 0.85 and np.median(p[X[400:, 0] < -0.2]) < 1.0, "hurdle self-check failed"
    print("hurdle self-check ok")
    if XGBRegressor is not None:   # boosted trees must learn the same step function through the same log1p wrapper
        for name in ("14 XGBoost", "15 LightGBM"):
            m = TransformedTargetRegressor(models()[name], func=np.log1p, inverse_func=np.expm1).fit(X[:400], y[:400])
            assert r2_score(y[400:], m.predict(X[400:])) > 0.85, f"{name} self-check failed"
        print("xgboost / lightgbm self-check ok")


def _cli():
    if sys.argv[1:2] == ["--check"]:
        _check_hurdle()
    elif sys.argv[1:2] == ["--learning-curve"]:
        files = sorted(glob.glob(os.path.join("outputs", "clean", "*_clean.csv")))
        learning_curve(sys.argv[2] if len(sys.argv) > 2 else files[-1])
    else:
        main()


if __name__ == "__main__":
    # run through the imported module, so pickled classes (Hurdle) are saved as train_models.Hurdle, not __main__.Hurdle,
    # and the .joblib files load in app.py / tune_models.py
    import train_models
    train_models._cli()
