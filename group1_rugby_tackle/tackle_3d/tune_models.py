"""Hyperparameter tuning of the strongest models from train_models.py (NEXT_STEPS step 2).

Same features, same train/test split and same target transforms as train_models.py, so the tuned scores sit next to
r2_test.csv. Tuning = RandomizedSearchCV on the TRAIN part only (inner KFold); the test set is touched once at the end.
Output: outputs/ml2/tuned.csv (best params, r2_cv, r2_test, gain over the default), outputs/ml2/models/<target>.joblib is
replaced only when the tuned model beats the saved one on CV.
Run:  python tune_models.py [clean.csv]      (default: newest outputs/clean/*_clean.csv)
      ITER x CV fits per model per target: 25 x 5 x 5 models x 7 targets ~ 4400 fits. Trees are fast; MLP is the slow one.
"""
import glob
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import train_models as TM

warnings.filterwarnings("ignore")

# ========================= ปรับตรงนี้ =========================
ITER = 25              # จำนวนชุด hyperparameter ที่สุ่มลองต่อโมเดล
TUNE = ["09 RandomForest", "10 HistGB", "11 ExtraTrees", "12 MLP", "13 Hurdle(ExtraTrees)", "14 XGBoost", "15 LightGBM"]
# =============================================================
leaf, feats_ = randint(1, 10), uniform(0.3, 0.7)          # min_samples_leaf, max_features (fraction)
SPACE = {   # keys are relative to the model; "m__" = inside the scaler pipeline, "reg__"/"clf__" = hurdle stages
    "09 RandomForest": {"n_estimators": randint(200, 800), "min_samples_leaf": leaf, "max_features": feats_, "max_depth": [None, 10, 20]},
    "10 HistGB": {"learning_rate": loguniform(0.01, 0.2), "max_iter": randint(100, 800), "max_leaf_nodes": randint(8, 64),
                  "min_samples_leaf": randint(5, 60), "l2_regularization": loguniform(1e-4, 10)},
    "11 ExtraTrees": {"n_estimators": randint(200, 800), "min_samples_leaf": leaf, "max_features": feats_, "max_depth": [None, 10, 20]},
    "12 MLP": {"m__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64), (128, 64, 32)], "m__alpha": loguniform(1e-5, 1e-1),
               "m__learning_rate_init": loguniform(1e-4, 1e-2), "m__batch_size": [32, 64, 128]},
    "13 Hurdle(ExtraTrees)": {"clf__min_samples_leaf": leaf, "clf__max_features": feats_, "reg__min_samples_leaf": leaf,
                              "reg__max_features": feats_, "hit": [1.0, 10.0, 50.0]},
    "14 XGBoost": {"n_estimators": randint(200, 1200), "learning_rate": loguniform(0.01, 0.2), "max_depth": randint(3, 10),
                   "min_child_weight": loguniform(0.5, 20), "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
                   "reg_lambda": loguniform(1e-3, 10)},
    "15 LightGBM": {"n_estimators": randint(200, 1200), "learning_rate": loguniform(0.01, 0.2), "num_leaves": randint(8, 128),
                    "min_child_samples": randint(5, 60), "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
                    "reg_lambda": loguniform(1e-3, 10)},
}


def pipe(name, est, target):
    """Exactly the wrapping used in train_models.main (imputer, then target transform), params prefixed to match."""
    body = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0)), ("est", est)])
    if name.startswith("13"):
        return body, "est__"
    if target in TM.LOG_TARGETS:
        return TransformedTargetRegressor(body, func=np.log1p, inverse_func=np.expm1), "regressor__est__"
    return TransformedTargetRegressor(body, transformer=StandardScaler()), "regressor__est__"


def main():
    files = sorted(glob.glob(os.path.join("outputs", "clean", "*_clean.csv")))
    src = sys.argv[1] if len(sys.argv) > 1 else files[-1]
    d = pd.read_csv(src)
    TM.use_targets(d)
    feats = TM.feature_columns(d)
    X = d[feats]
    tr, te = train_test_split(np.arange(len(d)), test_size=TM.TEST_SIZE, random_state=TM.SEED)   # same split as train_models
    out = os.path.join("outputs", "ml2")
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    base = pd.read_csv(os.path.join(out, "metrics_long.csv")) if os.path.exists(os.path.join(out, "metrics_long.csv")) else None
    print(f"{src}: {len(d)} rows, {len(feats)} features, train {len(tr)} / test {len(te)}, {ITER} draws x {TM.CV}-fold")

    tune = [n for n in TUNE if n in TM.models()]   # xgboost / lightgbm drop out if not installed
    rows = []
    for t in TM.TARGETS:
        y = d[t].to_numpy()
        for name in tune:
            p, pre = pipe(name, TM.models()[name], t)
            search = RandomizedSearchCV(p, {pre + k: v for k, v in SPACE[name].items()}, n_iter=ITER, scoring="r2",
                                        cv=KFold(TM.CV, shuffle=True, random_state=TM.SEED), random_state=TM.SEED, n_jobs=-1)
            search.fit(X.iloc[tr], y[tr])
            r2_test = r2_score(y[te], search.predict(X.iloc[te]))
            old = base[(base.target == t) & (base.model == name)] if base is not None else pd.DataFrame()
            rows.append(dict(target=t, model=name, r2_cv=search.best_score_, r2_test=r2_test,
                             r2_test_default=old["r2_test"].iloc[0] if len(old) else np.nan,
                             params={k.replace(pre, ""): v for k, v in search.best_params_.items()}, est=search.best_estimator_))
            print(f"{t:22s} {name:24s} cv {search.best_score_:.3f}  test {r2_test:.3f}"
                  + (f"  (default {rows[-1]['r2_test_default']:.3f})" if len(old) else ""), flush=True)

        best = max((r for r in rows if r["target"] == t), key=lambda r: r["r2_cv"])   # pick by CV, never by test
        path = os.path.join(out, "models", f"{t}.joblib")
        saved_cv = base.loc[(base.target == t), "r2_cv"].max() if base is not None else -np.inf
        if best["r2_cv"] > saved_cv:
            joblib.dump(dict(model=best["est"], features=feats, name=best["model"] + " (tuned)", params=best["params"]), path)
            print(f"  -> {path} replaced by tuned {best['model']}")

    res = pd.DataFrame([{k: v for k, v in r.items() if k != "est"} for r in rows])
    res["gain"] = res["r2_test"] - res["r2_test_default"]
    res.round(4).to_csv(os.path.join(out, "tuned.csv"), index=False)
    print("\n", res.pivot(index="model", columns="target", values="r2_test")[TM.TARGETS].round(3).to_string())
    print("saved ->", os.path.join(out, "tuned.csv"))


if __name__ == "__main__":
    main()
