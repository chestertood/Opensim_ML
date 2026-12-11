"""Baselines for the muscle-force surrogate + shared helpers (train_dl.py imports them).

    python train_baselines.py angles            # E1: joint angles only (no force plate)
    python train_baselines.py angles+grf        # E2: + ground reaction force
    python train_baselines.py all               # E3: + body (mass, height, leg length, sex)

Models: mean   = training-set mean curve (floor every model must beat)
        ridge  = ridge regression, flattened curves in -> flattened curves out
        xgb    = XGBoost on flattened curves -> PCA scores of the target curves
Validation: GroupKFold by SUBJECT (no person in both train and test); scaling fitted on the training fold only.
Out: outputs/dl_results.csv (appended: model x features x muscle, mean and SD over folds)
     outputs/dl_pred_<model>_<features>.npz (out-of-fold predictions, for the bias / group x fatigue checks)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
FOLDS, SEED = 5, 0
FEATURES = ("angles", "angles+grf", "all")


def load_data(features):
    """-> X (N, T, F), Y (N, T, M), meta (N rows), muscle names. Only QC-usable samples."""
    assert features in FEATURES, f"features must be one of {FEATURES}"
    d = np.load(os.path.join(OUT, "dl_dataset.npz"))
    meta = pd.read_csv(os.path.join(OUT, "dl_meta.csv"))
    X = d["X_angles"]
    if features != "angles":
        X = np.concatenate([X, d["X_grf"]], axis=2)
    if features == "all":
        X = np.concatenate([X, np.repeat(d["X_static"][:, None, :], X.shape[1], axis=1)], axis=2)
    keep = meta.usable.values
    return X[keep], d["Y_force"][keep], meta[keep].reset_index(drop=True), list(d["muscles"])


def folds(meta):
    k = min(FOLDS, meta["sub"].nunique())
    return GroupKFold(n_splits=k).split(meta, groups=meta["sub"])


def standardize(train, *others):
    """Per-feature z-score with mean/SD from the training fold (over samples and time)."""
    mu = train.mean(axis=(0, 1))
    sd = train.std(axis=(0, 1)) + 1e-8
    return [(a - mu) / sd for a in (train, *others)] + [(mu, sd)]


def metrics(Y, P):
    """Per muscle: RMSE (BW), nRMSE (% of mean true peak), r (mean per-sample curve correlation),
    peak error (BW) and peak timing error (% of phase)."""
    out = []
    for j in range(Y.shape[2]):
        y, p = Y[:, :, j], P[:, :, j]
        rmse = np.sqrt(np.mean((y - p) ** 2))
        r = np.nanmean([np.corrcoef(a, b)[0, 1] for a, b in zip(y, p)])
        out.append(dict(rmse=rmse, nrmse=100 * rmse / y.max(1).mean(), r=r,
                        peak_err=np.mean(np.abs(p.max(1) - y.max(1))),
                        peak_time_err=100 * np.mean(np.abs(p.argmax(1) - y.argmax(1))) / y.shape[1]))
    return out


def evaluate(model_name, features, fit_predict):
    """fit_predict(Xtr, Ytr, meta_tr, Xte) -> Pte. Runs the subject folds, saves metrics + out-of-fold predictions."""
    X, Y, meta, muscles = load_data(features)
    P = np.zeros_like(Y)
    rows = []
    for k, (tr, te) in enumerate(folds(meta)):
        P[te] = fit_predict(X[tr], Y[tr], meta.iloc[tr], X[te])
        for mus, m in zip(muscles, metrics(Y[te], P[te])):
            rows.append(dict(fold=k, muscle=mus, **m))
        print(f"  {model_name} {features} fold {k}: test {meta.iloc[te]['sub'].nunique()} subjects, "
              f"mean r {np.mean([r['r'] for r in rows[-len(muscles):]]):.2f}", flush=True)
    res = pd.DataFrame(rows).groupby("muscle", sort=False).agg(["mean", "std"])
    res.columns = [f"{a}_{b}" for a, b in res.columns]
    res = res.drop(columns=["fold_mean", "fold_std"]).reset_index()
    res.insert(0, "features", features)
    res.insert(0, "model", model_name)
    f = os.path.join(OUT, "dl_results.csv")
    res.to_csv(f, mode="a", index=False, header=not os.path.exists(f))
    np.savez_compressed(os.path.join(OUT, f"dl_pred_{model_name}_{features}.npz"), Y=Y, P=P,
                        trial=meta.trial.values, side=meta.side.values)
    print(res[["muscle", "rmse_mean", "nrmse_mean", "r_mean", "peak_err_mean"]].round(3).to_string(index=False))
    return res


def mean_curve(Xtr, Ytr, mtr, Xte):
    return np.repeat(Ytr.mean(0, keepdims=True), len(Xte), axis=0)


def ridge(Xtr, Ytr, mtr, Xte):
    Xtr, Xte, _ = standardize(Xtr, Xte)
    m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Xtr.reshape(len(Xtr), -1), Ytr.reshape(len(Ytr), -1))
    return m.predict(Xte.reshape(len(Xte), -1)).reshape(len(Xte), *Ytr.shape[1:])


def xgb(Xtr, Ytr, mtr, Xte, n_pc=12):
    from xgboost import XGBRegressor
    Xtr, Xte, _ = standardize(Xtr, Xte)
    pca = PCA(n_components=min(n_pc, len(Ytr) - 1)).fit(Ytr.reshape(len(Ytr), -1))
    Z = pca.transform(Ytr.reshape(len(Ytr), -1))
    xt, xe = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
    Zp = np.column_stack([XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                       colsample_bytree=0.5, random_state=SEED).fit(xt, Z[:, c]).predict(xe)
                          for c in range(Z.shape[1])])
    return pca.inverse_transform(Zp).reshape(len(Xte), *Ytr.shape[1:])


if __name__ == "__main__":
    feats = sys.argv[1] if len(sys.argv) > 1 else "angles"
    for name, fn in (("mean", mean_curve), ("ridge", ridge), ("xgb", xgb)):
        evaluate(name, feats, fn)
