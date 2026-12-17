"""Region-at-risk classifiers (NEXT_STEPS step 4): from how the carrier is tackled, predict WHERE the load is dangerous.

Labels come from add_risk_flags.REGIONS (load / reference tolerance, CAL), computed here from the cleaned CSV:
  A. flag_<region>  = ratio >= 1 (binary, rare: imbalanced). Per region: class weights, probability threshold chosen on
                      out-of-fold predictions of the TRAIN part (max F1), then applied once to the test part.
                      Reported: base rate, precision, recall, F1, PR-AUC (average precision; chance level = base rate).
  B. top_region     = region with the highest ratio (always defined, 3 classes): "which body part carries the most
                      relative load". Reported: balanced accuracy, macro F1, confusion matrix.
Same features / split seed as train_models.py (inputs only: no loads, no risk columns -> no leakage).
These are simulator labels against car-crash/cadaver references: relative risk ranking, NOT injury prediction.
Output: outputs/ml2/risk_flags.csv, risk_top_region.csv, risk_top_confusion.csv
Run:  python train_risk.py [clean.csv]     (default: newest outputs/clean/*_clean.csv)
      python train_risk.py --check         (self-check on synthetic data, no dataset needed)
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import add_risk_flags as ARF
import train_models as TM

warnings.filterwarnings("ignore")

# ========================= ปรับตรงนี้ =========================
MIN_POS = 10           # ถ้าชุด train มีเคสเสี่ยงน้อยกว่านี้ ข้ามภูมิภาคนั้น (เรียนไม่ได้) -> ต้องรันเคสเพิ่ม
CV = 5
# =============================================================


def classifiers():
    imp = lambda m, scale=False: Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0))]   # noqa: E731
                                          + ([("sc", StandardScaler())] if scale else []) + [("m", m)])
    out = {
        "LogReg": imp(LogisticRegression(class_weight="balanced", max_iter=5000), scale=True),
        "RandomForest": imp(RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced_subsample", random_state=TM.SEED, n_jobs=-1)),
        "ExtraTrees": imp(ExtraTreesClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=TM.SEED, n_jobs=-1)),
        "HistGB": imp(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=TM.SEED)),
    }
    if TM.LGBMRegressor is not None:
        from lightgbm import LGBMClassifier
        out["LightGBM"] = imp(LGBMClassifier(n_estimators=400, learning_rate=0.03, class_weight="balanced",
                                             random_state=TM.SEED, n_jobs=-1, verbose=-1))
    return out


def labels(d):
    """risk ratio per region (same formula as add_risk_flags.py), binary flags, top region."""
    r = pd.DataFrame({k: d[col] / (ref * cal) for k, (col, ref, _, cal) in ARF.REGIONS.items() if col in d}, index=d.index)
    return r, (r >= 1).astype(int), r.idxmax(axis=1)


def best_threshold(y, p):
    """Threshold that maximises F1 on out-of-fold train predictions (never on the test set)."""
    cands = np.unique(np.round(p, 3))
    f1s = [f1_score(y, p >= c, zero_division=0) for c in cands]
    return float(cands[int(np.argmax(f1s))])


def flag_models(X, flags, tr, te):
    rows = []
    for reg in flags:
        y = flags[reg].to_numpy()
        n_pos = int(y[tr].sum())
        if n_pos < MIN_POS:
            print(f"{reg:11s} skipped: {n_pos} risky cases in train (< MIN_POS {MIN_POS}); run more cases")
            rows.append(dict(region=reg, model="-", base_rate=y.mean(), n_pos_train=n_pos))
            continue
        for name, clf in classifiers().items():
            oof = cross_val_predict(clone(clf), X.iloc[tr], y[tr], method="predict_proba",
                                    cv=StratifiedKFold(CV, shuffle=True, random_state=TM.SEED))[:, 1]
            thr = best_threshold(y[tr], oof)
            p = clone(clf).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            hat = p >= thr
            rows.append(dict(region=reg, model=name, base_rate=y.mean(), n_pos_train=n_pos, n_pos_test=int(y[te].sum()),
                             threshold=thr, pr_auc_cv=average_precision_score(y[tr], oof), pr_auc_test=average_precision_score(y[te], p),
                             precision=precision_score(y[te], hat, zero_division=0), recall=recall_score(y[te], hat, zero_division=0),
                             f1=f1_score(y[te], hat, zero_division=0)))
        r = pd.DataFrame([x for x in rows if x["region"] == reg and x["model"] != "-"]).sort_values("pr_auc_cv", ascending=False)
        print(f"\nflag {reg}: {y.mean() * 100:.1f}% risky  (PR-AUC chance level = {y.mean():.3f})")
        print(r[["model", "pr_auc_cv", "pr_auc_test", "precision", "recall", "f1", "threshold"]].round(3).to_string(index=False))
    return pd.DataFrame(rows)


def top_models(X, top, tr, te):
    y = top.to_numpy()
    rows, best = [], None
    for name, clf in classifiers().items():
        cv = cross_val_predict(clone(clf), X.iloc[tr], y[tr], cv=StratifiedKFold(CV, shuffle=True, random_state=TM.SEED))
        p = clone(clf).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        rows.append(dict(model=name, bal_acc_cv=balanced_accuracy_score(y[tr], cv), bal_acc_test=balanced_accuracy_score(y[te], p),
                         macro_f1_test=f1_score(y[te], p, average="macro")))
        if best is None or rows[-1]["bal_acc_cv"] > best[0]:   # pick by CV, not test
            best = (rows[-1]["bal_acc_cv"], name, p)
    res = pd.DataFrame(rows).sort_values("bal_acc_cv", ascending=False)
    classes = sorted(set(y))
    cm = pd.DataFrame(confusion_matrix(y[te], best[2], labels=classes), index=[f"true_{c}" for c in classes],
                      columns=[f"pred_{c}" for c in classes])
    print(f"\ntop region (classes: {pd.Series(y).value_counts().to_dict()}, chance balanced acc = {1 / len(classes):.2f})")
    print(res.round(3).to_string(index=False))
    print(f"confusion matrix, test, best by CV = {best[1]}:\n{cm}")
    return res, cm


def run(d, out=None):
    feats = TM.feature_columns(d)
    X = d[feats]
    ratios, flags, top = labels(d)
    tr, te = train_test_split(np.arange(len(d)), test_size=TM.TEST_SIZE, random_state=TM.SEED, stratify=flags.max(axis=1))
    print(f"{len(d)} rows, {len(feats)} features, train {len(tr)} / test {len(te)}, CAL = {ARF.CAL}")
    fl = flag_models(X, flags, tr, te)
    tp, cm = top_models(X, top, tr, te)
    if out:
        os.makedirs(out, exist_ok=True)
        fl.round(4).to_csv(os.path.join(out, "risk_flags.csv"), index=False)
        tp.round(4).to_csv(os.path.join(out, "risk_top_region.csv"), index=False)
        cm.to_csv(os.path.join(out, "risk_top_confusion.csv"))
        print("saved ->", out)
    return fl, tp


def _check():
    """Synthetic: shoulder load rises with x0, thigh with x1, hic with x2 -> flags and top region must be learnable."""
    rng = np.random.default_rng(0)
    n = 1500
    X = pd.DataFrame(rng.uniform(0, 1, (n, 4)), columns=["speed", "mass", "lean", "height"])
    d = X.assign(contact_shoulder_N=3500 * X.speed ** 2, contact_thigh_knee_N=9000 * X.mass ** 2, hic15=900 * X.lean ** 2)
    fl, tp = run(d)
    assert (fl.dropna(subset=["pr_auc_test"]).groupby("region")["pr_auc_test"].max() > 0.8).all(), "flag self-check failed"
    assert tp["bal_acc_test"].max() > 0.8, "top-region self-check failed"
    print("\ntrain_risk self-check ok")


def main():
    files = sorted(glob.glob(os.path.join("outputs", "clean", "*_clean.csv")))
    src = sys.argv[1] if len(sys.argv) > 1 else files[-1]
    print(src)
    run(pd.read_csv(src), os.path.join("outputs", "ml2"))


if __name__ == "__main__":
    _check() if sys.argv[1:2] == ["--check"] else main()
