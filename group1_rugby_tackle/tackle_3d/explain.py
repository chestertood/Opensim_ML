"""WHY does the surrogate predict what it predicts? (priority list item 2: findings, not just R2)

1. SHAP (TreeExplainer on ExtraTrees, the best family in train_models.py) per target:
   - grouped importance: mean |SHAP| summed over feature groups (attack angle, technique, number of tacklers, speed,
     tackler size, carrier size, ...) -> heatmap groups x targets = "what drives which load"
   - top-10 single features per target
2. Attack-direction sweep (the project's own question): ONE tackler of each technique, everything else at the
   dataset median, contact angle 0-355 deg -> predicted carrier load, polar plot. Closing speed / momentum are
   recomputed for each angle from the two running speeds (same geometry as tackle_3d.build), so inputs stay consistent;
   directions the tackler cannot reach (slower than the carrier, from behind) are left empty.
Predictions are the simulator's world (relative trends), not injury probabilities.
   Run twice: real speeds, and closing speed FIXED (= pure effect of the side that is hit).
Output: outputs/explain/shap_groups.csv/.png, shap_top_features.png, angle_sweep[_fixed_speed].csv/.png
Run:  python explain.py [clean.csv]      (default: newest outputs/clean/*_clean.csv)
      python explain.py --check          (geometry self-check, no data needed)
"""
import glob
import os
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

import train_models as TM

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")

# ========================= ปรับตรงนี้ =========================
TARGETS = TM.TARGETS                    # load ที่จะอธิบาย
SWEEP_TARGETS = ["contact_shoulder_N", "head_g", "contact_thigh_knee_N", "contact_total_N"]
TECHNIQUES = ["upright", "shoulder", "dive", "dive_chest", "free"]
N_SHAP = 500           # ใช้กี่แถวคำนวณ SHAP (ชุดใหญ่ช้า)
# =============================================================
GROUPS = [   # (group name, test on feature name); first match wins
    ("head position", lambda f: f.endswith("_head_beside")),
    ("attack angle", lambda f: f.endswith(("_sin", "_cos"))),
    ("technique", lambda f: "_is_" in f),
    ("number of tacklers", lambda f: f in ("n_tacklers", "has_t2", "has_t3")),
    ("arrival delay", lambda f: f.endswith("_delay")),
    ("closing speed / momentum", lambda f: "closing" in f or "momentum" in f or f == "opp_speed_max"),
    ("tackler speed", lambda f: f.startswith("t") and f.endswith("_speed")),
    ("tackler size", lambda f: f.endswith(("_mass", "_height")) or f == "opp_mass"),
    ("tackler posture", lambda f: f.startswith("t") and f.endswith(("_lean", "_arms"))),
    ("carrier speed", lambda f: f == "speed"),
    ("carrier size", lambda f: f in ("mass", "height")),
    ("carrier posture", lambda f: f in ("lean", "arms")),
]
COLORS = ["#2a6fdb", "#e0782c", "#3a9c5b", "#c43c5c", "#8e5bd0"]   # fixed order = TECHNIQUES


def group_of(f):
    return next((g for g, test in GROUPS if test(f)), "other")


def closing_speed(phi_deg, s_c, s_t):
    """Closing speed for a tackler seen at contact angle phi (0 = in front of the carrier, 90 = his left, as in
    tackle_3d) when the carrier runs at s_c along +x and the tackler at s_t. NaN if the tackler can't get there."""
    cu = s_c * np.cos(np.radians(phi_deg))          # carrier velocity . u, u = direction carrier -> tackler
    disc = cu ** 2 - s_c ** 2 + s_t ** 2
    c = cu + np.sqrt(np.where(disc >= 0, disc, np.nan))
    return np.where(c > 0, c, np.nan)


def feature_row(carrier, tacklers, techniques=TECHNIQUES):
    """One model input row, built exactly like clean_data.py does from a dataset row (used by app.py).
    carrier: dict(height, mass, speed, lean, arms); tacklers: list of dict(technique, head_pos, angle, speed, height, mass,
    lean, arms, delay), angle = contact angle (0 = head-on, 90 = carrier's left). Preset techniques use their own
    lean/arms (as tackle_3d.summary does). Returns (row dict, closing speeds); closing speed NaN = direction unreachable."""
    from tackle_3d import TECHNIQUES as PRESET
    row = dict(carrier, n_tacklers=len(tacklers), has_t2=int(len(tacklers) >= 2), has_t3=int(len(tacklers) >= 3),
               carrier_momentum=carrier["mass"] * carrier["speed"])
    cs_all = []
    for j in range(1, 4):
        t = tacklers[j - 1] if j <= len(tacklers) else None
        if t is None:
            continue   # absent tackler: its columns stay missing (NaN), as in the dataset
        cs = float(closing_speed(t["angle"], carrier["speed"], t["speed"]))
        cs_all.append(cs)
        pre = PRESET.get(t["technique"], {})
        a = np.radians(t["angle"])
        row.update({f"t{j}_height": t["height"], f"t{j}_mass": t["mass"], f"t{j}_speed": t["speed"],
                    f"t{j}_lean": pre.get("lean", t.get("lean", 0.0)), f"t{j}_arms": pre.get("arms", t.get("arms", 0.0)),
                    f"t{j}_closing_speed": cs, f"t{j}_sin": np.sin(a), f"t{j}_cos": np.cos(a),
                    f"t{j}_momentum": t["mass"] * cs, f"t{j}_head_beside": float(t.get("head_pos") == "beside")})
        if j > 1:
            row[f"t{j}_delay"] = t.get("delay", 0.0)
        for k in techniques:
            row[f"t{j}_is_{k}"] = float(t["technique"] == k)
    row["opp_mass"] = sum(t["mass"] for t in tacklers)
    row["opp_speed_max"] = max(t["speed"] for t in tacklers)
    row["total_closing_momentum"] = sum(row[f"t{j}_momentum"] for j in range(1, len(tacklers) + 1))
    return row, cs_all


def fit(X, y):
    return ExtraTreesRegressor(400, min_samples_leaf=2, random_state=TM.SEED, n_jobs=-1).fit(X.fillna(0), y)


def shap_part(d, feats, out):
    import shap
    X = d[feats].fillna(0)
    rows = X.sample(min(N_SHAP, len(X)), random_state=TM.SEED)
    imp = {}
    for t in TARGETS:
        sv = shap.TreeExplainer(fit(X, d[t])).shap_values(rows)
        imp[t] = pd.Series(np.abs(sv).mean(axis=0), index=feats)
        print(f"  shap {t} done", flush=True)
    imp = pd.DataFrame(imp)
    grp = imp.groupby(imp.index.map(group_of)).sum()
    share = grp / grp.sum()                         # share of the total |SHAP| per target (columns sum to 1)
    share = share.loc[share.max(axis=1).sort_values(ascending=False).index]
    share.round(4).to_csv(os.path.join(out, "shap_groups.csv"))
    imp.round(4).to_csv(os.path.join(out, "shap_features.csv"))

    fig, ax = plt.subplots(figsize=(1.3 * len(TARGETS) + 3, 0.45 * len(share) + 1.5))
    im = ax.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=share.to_numpy().max(), aspect="auto")
    ax.set_xticks(range(len(TARGETS)), TARGETS, rotation=30, ha="right")
    ax.set_yticks(range(len(share)), share.index)
    for i in range(len(share)):
        for j in range(len(TARGETS)):
            v = share.iat[i, j]
            ax.text(j, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=8, color="white" if v > 0.6 * share.to_numpy().max() else "#222")
    fig.colorbar(im, label="share of mean |SHAP|")
    ax.set_title("What drives each carrier load (SHAP, ExtraTrees)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "shap_groups.png"), dpi=120)

    n = len(TARGETS)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.2 * ((n + 1) // 2), 7.5))
    for ax, t in zip(axes.ravel(), TARGETS):
        top = imp[t].sort_values().tail(10)
        ax.barh(top.index, top.values, color="#2a6fdb", height=0.6)
        ax.set_title(t, fontsize=10)
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", alpha=0.25)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Top-10 inputs per target (mean |SHAP|, target units)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "shap_top_features.png"), dpi=110)
    print("\nshare of |SHAP| per group (columns = targets):")
    print((share * 100).round(0).to_string())


def sweep_part(d, feats, out, fixed=False):
    """fixed=False: real running speeds (closing speed changes with direction).
    fixed=True : closing speed held at the single-tackler median = the pure effect of WHERE the carrier is hit."""
    X = d[feats]
    base = X.median(numeric_only=True)
    one = d[d["n_tacklers"] == 1]                    # medians of single-tackler cases for the tackler's own inputs
    base[[c for c in feats if c.startswith("t1_")]] = one[[c for c in feats if c.startswith("t1_")]].median()
    for c in feats:                                  # remove tacklers 2-3
        if c.startswith(("t2_", "t3_")):
            base[c] = np.nan
    base[["n_tacklers", "has_t2", "has_t3"]] = [1, 0, 0]
    phis = np.arange(0, 360, 5)
    cs = np.full(len(phis), base["t1_closing_speed"]) if fixed else closing_speed(phis, base["speed"], base["t1_speed"])
    tag = "_fixed_speed" if fixed else ""
    rows = []
    for t in SWEEP_TARGETS:
        m = fit(X, d[t])
        for tech in TECHNIQUES:
            g = pd.DataFrame([base] * len(phis))
            g["t1_sin"], g["t1_cos"] = np.sin(np.radians(phis)), np.cos(np.radians(phis))
            for k in TECHNIQUES:
                g[f"t1_is_{k}"] = float(k == tech)
            g["t1_closing_speed"] = cs
            g["t1_momentum"] = g["t1_mass"] * cs
            g["opp_speed_max"], g["total_closing_momentum"] = g["t1_speed"], g["t1_momentum"]
            p = np.where(np.isnan(cs), np.nan, m.predict(g[feats].fillna(0)))
            rows += [dict(target=t, technique=tech, angle=a, closing_speed=c, pred=v) for a, c, v in zip(phis, cs, p)]
    r = pd.DataFrame(rows)
    r.round(3).to_csv(os.path.join(out, f"angle_sweep{tag}.csv"), index=False)

    fig, axes = plt.subplots(1, len(SWEEP_TARGETS), figsize=(4.6 * len(SWEEP_TARGETS), 5), subplot_kw=dict(projection="polar"))
    for ax, t in zip(axes, SWEEP_TARGETS):
        for c, tech in zip(COLORS, TECHNIQUES):
            q = r[(r.target == t) & (r.technique == tech)]
            th = np.radians(np.append(q.angle, q.angle.iloc[0]))
            ax.plot(th, np.append(q.pred, q.pred.iloc[0]), color=c, lw=2, label=tech)
        ax.set_theta_zero_location("N")              # 0 deg = in front of the carrier (up), 90 = his left
        ax.set_theta_direction(1)
        ax.set_title(t, fontsize=10, pad=14)
        ax.tick_params(labelsize=7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(TECHNIQUES), fontsize=9, frameon=False)
    how = (f"closing speed fixed at {base['t1_closing_speed']:.1f} m/s" if fixed else
           f"carrier {base['speed']:.1f} m/s, tackler {base['t1_speed']:.1f} m/s")
    fig.suptitle(f"Predicted carrier load vs attack direction, 1 tackler, other inputs at median ({how}). "
                 "0° = head-on, 90° = carrier's left", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    fig.savefig(os.path.join(out, f"angle_sweep{tag}.png"), dpi=120)
    worst = r.loc[r.groupby(["target", "technique"])["pred"].idxmax()][["target", "technique", "angle", "pred"]]
    print(f"\nworst attack direction per technique (deg, predicted value){' at FIXED closing speed' if fixed else ''}:")
    print(worst.round(1).to_string(index=False))


def _check():
    s_c, s_t = 4.0, 6.0
    cs = closing_speed(np.array([0.0, 90.0, 180.0]), s_c, s_t)
    assert np.allclose(cs[0], s_c + s_t), cs                  # head-on: speeds add
    assert np.allclose(cs[2], s_t - s_c), cs                  # from behind: tackler must out-run the carrier
    assert np.allclose(cs[1], np.sqrt(s_t ** 2 - s_c ** 2)), cs   # side: relative velocity perpendicular to u
    assert np.isnan(closing_speed(180.0, 6.0, 4.0)), "slower tackler from behind must be unreachable"
    c = dict(height=1.85, mass=95.0, speed=4.0, lean=10.0, arms=20.0)
    t = dict(technique="dive", head_pos="beside", angle=0.0, speed=6.0, height=1.8, mass=85.0, lean=0.0, arms=0.0)
    row, cs = feature_row(c, [t, dict(t, angle=90.0, technique="free", lean=30.0, arms=60.0)])
    assert row["t1_lean"] == 75 and row["t2_lean"] == 30.0 and row["n_tacklers"] == 2 and row["has_t3"] == 0
    assert np.isclose(row["t1_momentum"], 85 * 10) and row["t1_is_dive"] == 1.0 and row["t2_is_free"] == 1.0
    assert "t3_mass" not in row and np.isclose(row["total_closing_momentum"], 85 * (cs[0] + cs[1]))
    assert group_of("t2_sin") == "attack angle" and group_of("t1_is_dive") == "technique" and group_of("t1_mass") == "tackler size"
    print("explain self-check ok")


def main():
    files = sorted(glob.glob(os.path.join("outputs", "clean", "*_clean.csv")))
    src = sys.argv[1] if len(sys.argv) > 1 else files[-1]
    d = pd.read_csv(src)
    TM.use_targets(d)                                # TARGETS is the same list object: bric / neck_nij join if present
    feats = TM.feature_columns(d)
    out = os.path.join("outputs", "explain")
    os.makedirs(out, exist_ok=True)
    print(f"{src}: {len(d)} rows, {len(feats)} features")
    shap_part(d, feats, out)
    sweep_part(d, feats, out)
    sweep_part(d, feats, out, fixed=True)
    print("saved ->", out)


if __name__ == "__main__":
    _check() if sys.argv[1:2] == ["--check"] else main()
