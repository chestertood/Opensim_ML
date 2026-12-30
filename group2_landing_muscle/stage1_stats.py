"""Stage 1 statistics: does fatigue change muscle loading differently after ACL injury?

    python stage1_stats.py            # needs outputs/stage1_muscles.csv (python batch.py collect)
    STRICT=1 python stage1_stats.py   # sensitivity: only trials passing every Hicks 2015 threshold

Index limb = ACL group: injured leg; controls: the leg they fatigued (fatigue protocol was single-leg on that leg).
DJ: index-limb muscles of the bilateral landing. SLH: hops landed on the index leg.
  1. LMM per task x muscle x outcome: outcome ~ group * fatigued, random intercept per subject (trials = rows).
     Holm across muscles x outcomes, separately per effect and task.
  2. SPM1d two-way mixed ANOVA (group between, fatigue within) on the curves from IC -50 ms to the end of the shortest one (subject means),
     force and MTU strain; alpha Bonferroni over muscles.
Out: outputs/stage1_lmm.csv, stage1_spm.csv, stage1_means.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
import spm1d
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
MUSCLES = ["bflh", "semiten", "semimem", "vaslat", "recfem", "gasmed", "soleus"]  # hamstrings = ACL agonists
OUTCOMES = ["peak_force_bw", "peak_mtu_strain", "peak_fiber_strain", "neg_work_jkg"]
CURVES = ["force_bw", "mtu_strain"]
STRICT = bool(os.environ.get("STRICT"))
tag = "_strict" if STRICT else ""
warnings.filterwarnings("ignore")  # statsmodels convergence chatter; non-converged fits are flagged in the table

m = pd.read_csv(os.path.join(OUT, "stage1_muscles.csv"))
m = m[m["usable_strict" if STRICT else "usable"]]
m["base"] = m.muscle.str[:-2]
m = m[m.base.isin(MUSCLES) & (m.limb == "index")]
m = m[(m.task == "DJ") | (m.side == m.landing_leg)]  # SLH: only the leg that landed
m["acl"] = (m.group == "ACL").astype(int)
m["fat"] = m.fatigued.astype(int)
print(f"{m.trial.nunique()} trials, {m['sub'].nunique()} subjects "
      f"({m.groupby('group')['sub'].nunique().to_dict()}){' STRICT' if STRICT else ''}")

means = m.groupby(["task", "base", "group", "fatigued"])[OUTCOMES].agg(["mean", "std"]).round(4)
means.to_csv(os.path.join(OUT, f"stage1_means{tag}.csv"))

rows = []
for (task, mus), d in m.groupby(["task", "base"]):
    for y in OUTCOMES:
        try:
            r = smf.mixedlm(f"{y} ~ acl * fat", d, groups=d["sub"]).fit(reml=True)
        except Exception as e:  # singular design (e.g. one group only)
            print(f"  {task} {mus} {y}: {e}")
            continue
        for eff in ("acl", "fat", "acl:fat"):
            rows.append(dict(task=task, muscle=mus, outcome=y, effect=eff, coef=r.params[eff],
                             ci_lo=r.conf_int().loc[eff, 0], ci_hi=r.conf_int().loc[eff, 1],
                             p=r.pvalues[eff], converged=r.converged, n_trials=len(d), n_sub=d["sub"].nunique()))
lmm = pd.DataFrame(rows)
if len(lmm):
    lmm["p_holm"] = lmm.groupby(["task", "effect"]).p.transform(lambda p: multipletests(p, method="holm")[1])
    lmm.to_csv(os.path.join(OUT, f"stage1_lmm{tag}.csv"), index=False)
    print("LMM, Holm p < 0.05:")
    print(lmm[lmm.p_holm < 0.05].round(4).to_string(index=False) if (lmm.p_holm < 0.05).any() else "  none")

# --- SPM1d on subject-mean curves
def spm_effects(c, alpha):
    """[acl, fat, acl:fat] inference. c: rows (sub, acl, fat) sorted, both fatigue conditions for every subject.
    spm1d's mixed ANOVA needs equal group sizes. Otherwise: the same three tests as GLMs on each subject's mean and
    fatigue difference (2 x 2 design: F = t^2, same error df n - 2), two-tailed."""
    acl, fat = (c.index.get_level_values(k).values for k in ("acl", "fat"))
    if (acl == 1).sum() == (acl == 0).sum():
        F = spm1d.stats.anova2onerm(c.values, acl, fat, pd.factorize(c.index.get_level_values("sub"))[0])
        return list(F.inference(alpha))
    pre, post = c.values[fat == 0], c.values[fat == 1]
    X = np.column_stack([np.ones(len(pre)), acl[fat == 0] - 0.5])
    return [spm1d.stats.glm(y, X, con).inference(alpha, two_tailed=True)
            for y, con in (((pre + post) / 2, [0, 1]), (post - pre, [1, 0]), (post - pre, [0, 1]))]


ts = pd.concat(pd.read_csv(os.path.join(OUT, "so_" + t, "muscle_ts.csv.gz")) for t in m.trial.unique())
ts = ts.merge(m[["trial", "muscle", "sub", "task", "base", "acl", "fat"]], on=["trial", "muscle"])
ts["t_ms"] = (ts.t_ic * 1000).round().astype(int)
spm_rows, ends = [], set()
for (task, mus), d in ts.groupby(["task", "base"]):
    for y in CURVES:
        c = d.pivot_table(index=["sub", "acl", "fat"], columns="t_ms", values=y)
        both = c.index.get_level_values("sub").value_counts()
        c = c[c.index.get_level_values("sub").isin(both[both == 2].index)].sort_index()  # needs both conditions
        c = c.dropna(axis=1)  # after the filter: common window = shortest curve among the subjects actually tested
        if c.index.get_level_values("acl").nunique() < 2 or len(c) < 8:
            continue
        ends.add(f"{c.columns[0]}..{c.columns[-1]} ms, n = {len(c) // 2}")
        for name, eff in zip(("acl", "fat", "acl:fat"), spm_effects(c, 0.05 / len(MUSCLES))):
            for cl in eff.clusters if eff.h0reject else []:
                lo, hi = (c.columns[int(np.clip(round(x), 0, len(c.columns) - 1))] for x in cl.endpoints)
                spm_rows.append(dict(task=task, muscle=mus, curve=y, effect=name, from_ms=lo, to_ms=hi,
                                     p=cl.P if hasattr(cl, "P") else cl.p,  # cl.p since spm1d 0.5
                                     n_sub=len(c) // 2, window_end_ms=c.columns[-1]))
spm = pd.DataFrame(spm_rows, columns=["task", "muscle", "curve", "effect", "from_ms", "to_ms", "p", "n_sub", "window_end_ms"])
spm.to_csv(os.path.join(OUT, f"stage1_spm{tag}.csv"), index=False)
print(f"SPM1d clusters (alpha {0.05 / len(MUSCLES):.4f}; tested window {sorted(ends)}):")
print(spm.round(4).to_string(index=False) if len(spm) else "  none")
