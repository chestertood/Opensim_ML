"""Simulate tackle techniques 1-3 (upright, shoulder drive, dive) with the same two players, head-on.
Out (outputs/): tackle3d_<technique>.gif / .osim / _states.sto, techniques_compare.png, techniques_compare.csv
Run:  python run_techniques.py
"""
import os
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import tackle_3d as T  # noqa: E402

TECHS = ["upright", "shoulder", "dive"]
CARRIER = dict(H=1.85, mass=95.0, speed=3.0, lean=10.0, arms=20.0)
TACKLER = dict(angle=0.0, H=1.80, mass=85.0, speed=5.0, lean=0.0, arms=0.0)   # lean/arms unused: technique sets the pose


def one(tech):
    tag = f"_{tech}"
    model, people, res = T.run(save=True, carrier=dict(CARRIER), tacklers=[dict(TACKLER, technique=tech)], tag=tag)
    T.animate(model, people, os.path.join(T.OUT, f"tackle3d{tag}.gif"), tag=tag)
    return [dict(r, technique=tech) for r in T.summary(people, res)]


def main():
    with Pool(len(TECHS)) as pool:
        rows = [r for rs in pool.map(one, TECHS) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(T.OUT, "techniques_compare.csv"), index=False)
    show = ["head_g", "head_rad_s2", "hic15", "contact_total_N", "neck_xBW"] + [f"contact_{r}_N" for r in T.REGIONS]
    print(df.set_index(["technique", "role"])[show].round(1).T.to_string())

    regs = list(T.REGIONS)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for ax, tech in zip(axes, TECHS):
        d = df[df.technique == tech].set_index("role")
        for k, (role, col) in enumerate((("carrier", "#d03b3b"), ("tackler", "#2f6fbf"))):
            ax.bar([i + (k - 0.5) * 0.4 for i in range(len(regs))], [d.loc[role, f"contact_{r}_N"] / 1000 for r in regs],
                   0.36, color=col, label=role)
        ax.set_xticks(range(len(regs)))
        ax.set_xticklabels([r.replace("_", "/") for r in regs], rotation=30, ha="right")
        c, t = d.loc["carrier"], d.loc["tackler"]
        ax.set_title(f"{tech}\nhead g  carrier {c.head_g:.0f} / tackler {t.head_g:.0f}   "
                     f"neck xBW {c.neck_xBW:.1f} / {t.neck_xBW:.1f}", fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9")
    axes[0].set_ylabel("peak contact force, first 0.3 s (kN)")
    axes[0].legend(frameon=False)
    fig.suptitle("Where each player is hit: techniques 1-3, same players, head-on (contact stiffness not calibrated)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(T.OUT, "techniques_compare.png"), dpi=120)
    print("saved techniques_compare.png / .csv and tackle3d_<technique>.gif")


if __name__ == "__main__":
    main()
