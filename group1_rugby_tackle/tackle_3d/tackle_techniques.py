"""One-page picture of tackle techniques (schematic, NOT simulation output) -> outputs/tackle_techniques.pdf/.png
Side-view stick figures with the same segment lengths as tackle_3d.py (de Leva / Drillis-Contini ratios).
Blue = tackler, red = ball carrier, star = first contact point, arrow = tackler's motion.
Run:  python tackle_techniques.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse  # noqa: E402

from tackle_3d import ANKLE_H, OUT, SEG, SHOULDER_H  # noqa: E402

BLUE, RED, GRASS = "#2f6fbf", "#d03b3b", "#3a8c3a"
H = 1.8
L = {s: f * H for s, (_, f) in SEG.items()}


def up(t, f):
    return np.array([f * np.sin(np.radians(t)), np.cos(np.radians(t))])


def down(t, f):
    return np.array([f * np.sin(np.radians(t)), -np.cos(np.radians(t))])


def person(ax, x, f, a, color, lift=0.0, ball=False):
    """Absolute segment angles (deg): trunk/neck from vertical-up, limbs from vertical-down; + = towards facing f.
    Feet land on y = 0 unless lift > 0. Returns key points."""
    a = {"trunk": 10, "neck": 0, "thigh": 10, "shank": -5, "uarm": 20, "farm": 70, **a}
    a.setdefault("foot", a["shank"] + 90)
    p = {"hip": np.array([x, 0.0])}
    p["neck"] = p["hip"] + L["upper"] * up(a["trunk"], f)
    p["shoulder"] = p["hip"] + SHOULDER_H * H * up(a["trunk"], f)
    p["head"] = p["neck"] + 0.07 * H * up(a["trunk"] + a["neck"], f)
    p["knee"] = p["hip"] + L["thigh"] * down(a["thigh"], f)
    p["ankle"] = p["knee"] + L["shank"] * down(a["shank"], f)
    p["toe"] = p["ankle"] + 0.8 * L["foot"] * down(a["foot"], f)
    p["elbow"] = p["shoulder"] + L["uarm"] * down(a["uarm"], f)
    p["hand"] = p["elbow"] + L["farm"] * down(a["farm"], f)
    # standing: feet on the ground; airborne (lift > 0): lowest point of the whole body at y = lift
    low = min(p["ankle"][1] - ANKLE_H * H, p["toe"][1]) if lift == 0 else min(min(v[1] for v in p.values()), p["head"][1] - 0.11)
    for k in p:
        p[k] = p[k] + np.array([0, lift - low])
    kw = dict(color=color, lw=3.5, solid_capstyle="round")
    for chain in (("hip", "neck"), ("hip", "knee", "ankle", "toe"), ("shoulder", "elbow", "hand")):
        ax.plot(*np.array([p[k] for k in chain]).T, **kw)
    ax.add_patch(Circle(p["head"], 0.11, color=color, zorder=3))
    if ball:
        ax.add_patch(Ellipse(p["hand"] + np.array([0, 0.05]), 0.28, 0.17, color="#c8a165", zorder=4))
    return p


def star(ax, pt):
    ax.plot(*pt, marker="*", ms=20, color="gold", mec="k", zorder=6)


def arrow(ax, start, d, color=BLUE):
    ax.annotate("", xy=start + d, xytext=start, arrowprops=dict(arrowstyle="-|>", lw=2.5, color=color), zorder=5)


def carrier(ax, x=0.75, f=-1, **a):
    return person(ax, x, f, {"trunk": 12, "uarm": 25, "farm": 95, **a}, RED, ball=True)


def panel_upright(ax):
    c = carrier(ax)
    t = person(ax, -0.15, 1, {"trunk": 12, "uarm": 75, "farm": 95}, BLUE)
    star(ax, (t["shoulder"] + c["shoulder"]) / 2)
    arrow(ax, np.array([-0.9, 1.1]), np.array([0.5, 0]))


def panel_shoulder(ax):
    c = carrier(ax, 0.7)
    t = person(ax, -0.25, 1, {"trunk": 55, "neck": -35, "thigh": 45, "shank": -15, "uarm": 75, "farm": 85}, BLUE)
    star(ax, t["shoulder"] + np.array([0.08, 0]))
    arrow(ax, np.array([-1.0, 0.9]), np.array([0.5, 0]))


def panel_dive(ax):
    c = carrier(ax, 0.85)
    t = person(ax, -0.55, 1, {"trunk": 80, "neck": -50, "thigh": -95, "shank": -95, "foot": -170, "uarm": 95, "farm": 100},
               BLUE, lift=0.35)
    star(ax, t["shoulder"] + np.array([0.1, 0]))
    arrow(ax, t["hip"] + np.array([-0.2, 0.25]), np.array([0.6, -0.15]))


def panel_chop(ax):
    c = carrier(ax, 0.75)
    t = person(ax, -0.55, 1, {"trunk": 86, "neck": -60, "thigh": -92, "shank": -92, "foot": -175, "uarm": 92, "farm": 92},
               BLUE, lift=0.05)
    star(ax, c["knee"] + np.array([-0.08, -0.1]))
    arrow(ax, t["hip"] + np.array([-0.2, 0.25]), np.array([0.6, 0]))


def panel_smother(ax):
    c = carrier(ax, 0.6)
    t = person(ax, -0.2, 1, {"trunk": 5, "uarm": 115, "farm": 140}, BLUE)
    star(ax, c["hand"] + np.array([-0.05, 0.1]))
    arrow(ax, np.array([-0.9, 1.1]), np.array([0.5, 0]))


def panel_behind(ax):
    c = person(ax, 0.6, 1, {"trunk": 15, "thigh": 25, "shank": -30, "uarm": 35, "farm": 95}, RED, ball=True)   # running away
    t = person(ax, -0.85, 1, {"trunk": 78, "neck": -50, "thigh": -95, "shank": -95, "foot": -170, "uarm": 95, "farm": 100},
               BLUE, lift=0.25)
    star(ax, c["hip"] + np.array([-0.12, -0.15]))
    arrow(ax, np.array([-1.6, 0.9]), np.array([0.6, -0.1]))
    arrow(ax, c["neck"] + np.array([0.1, 0.25]), np.array([0.4, 0]), RED)


def panel_double(ax):
    c = carrier(ax, 0.1)
    t1 = person(ax, -0.85, 1, {"trunk": 15, "uarm": 80, "farm": 95}, BLUE)
    t2 = person(ax, 1.25, -1, {"trunk": 84, "neck": -55, "thigh": -92, "shank": -92, "foot": -175, "uarm": 92, "farm": 92},
                "#6f9fdf", lift=0.05)
    star(ax, (t1["shoulder"] + c["shoulder"]) / 2)
    star(ax, c["knee"] + np.array([0.08, -0.1]))


def panel_high(ax):
    c = carrier(ax, 0.75, trunk=8)
    t = person(ax, -0.15, 1, {"trunk": 8, "uarm": 95, "farm": 92}, BLUE)
    star(ax, c["neck"] + np.array([0.02, 0.05]))
    arrow(ax, np.array([-0.9, 1.1]), np.array([0.5, 0]))


def panel_spear(ax):
    t = person(ax, -0.25, 1, {"trunk": 35, "neck": -20, "thigh": 30, "shank": -10, "uarm": 120, "farm": 150}, BLUE)
    c = person(ax, 0.45, -1, {"trunk": 160, "neck": 10, "thigh": 175, "shank": 180, "uarm": 170, "farm": 170}, RED, lift=0.55)
    star(ax, c["head"] + np.array([0, -0.12]))
    arrow(ax, c["hip"] + np.array([0.35, 0.3]), np.array([0, -0.5]), RED)


def panel_angle(ax):
    """Top view: approach angle convention."""
    ax.add_patch(Ellipse((0, 0), 0.45, 0.25, color=RED))
    ax.annotate("", xy=(0.45, -0.42), xytext=(-0.45, -0.42), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=RED))
    ax.text(0, -0.5, "carrier runs", fontsize=8, va="top", ha="center", color=RED)
    for deg, lab in ((0, "0° front"), (90, "90° left"), (180, "180° behind"), (270, "270° right"), (45, "45°")):
        u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        ax.annotate("", xy=0.35 * u, xytext=1.05 * u, arrowprops=dict(arrowstyle="-|>", lw=2, color=BLUE))
        ax.text(*(1.25 * u), lab, ha="center", va="center", fontsize=9)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.5, 1.5)


def panel_head(ax, good):
    """Top view: tackler head beside (good) or in front of (bad) the carrier."""
    ax.add_patch(Ellipse((0, 0), 0.5, 0.3, color=RED))
    ax.annotate("", xy=(-0.8, 0), xytext=(-0.3, 0), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=RED))
    sz = -0.33 if good else 0.0
    ax.add_patch(Ellipse((0.55, 0.05 if good else 0.25), 0.3, 0.55, angle=0, color=BLUE, alpha=0.8))
    ax.add_patch(Circle((0.35, sz), 0.1, color=BLUE, zorder=3))
    if not good:
        ax.plot(0.35, sz, marker="x", ms=12, mew=3, color="k", zorder=4)
    ax.text(0, -0.75, "head beside the carrier\n(cheek to hip)" if good else "head in the carrier's path\n(hit by hip / knee)",
            ha="center", fontsize=9)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 0.8)


PANELS = [
    ("1. Upright front-on", panel_upright, "chest to chest", "lower"),
    ("2. Shoulder drive", panel_shoulder, "shoulder to waist, legs drive", "lower"),
    ("3. Dive tackle", panel_dive, "airborne, body horizontal", "head close to knees/hips"),
    ("4. Chop / ankle tackle", panel_chop, "very low, at the knees", "head near carrier's knees"),
    ("5. Smother (high wrap)", panel_smother, "arms around ball and chest", "stops the offload"),
    ("6. From behind", panel_behind, "chasing dive at the hips", "carrier falls forward on face"),
    ("7. Double tackle", panel_double, "one high + one low", "carrier folded / twisted"),
    ("8. High tackle (illegal)", panel_high, "arm / shoulder at the neck", "carrier head and neck"),
    ("9. Lift / spear (illegal)", panel_spear, "lifted, driven head-first", "carrier neck: worst"),
    ("10. Approach angle (top view)", panel_angle, "tackle_3d.py angle convention", ""),
    ("11. Head position: correct", lambda ax: panel_head(ax, True), "top view", "injury 2.7 / 1000 tackles"),
    ("12. Head position: wrong", lambda ax: panel_head(ax, False), "top view", "injury 69.4 / 1000 tackles"),
]


def main():
    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    for ax, (title, draw, how, risk) in zip(axes.flat, PANELS):
        draw(ax)
        side = "top view" not in title and "Head position" not in title
        if side:
            ax.axhline(0, color=GRASS, lw=5, zorder=0)
            ax.set_xlim(-1.9, 1.7)
            ax.set_ylim(-0.1, 2.3)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
        ax.text(0.0, -0.02, how + (f"\nrisk: {risk}" if risk else ""), transform=ax.transAxes, fontsize=9, va="top", color="0.25")
    fig.suptitle("Tackle techniques to simulate  (blue = tackler, red = ball carrier, ★ = first contact)", fontsize=15, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Schematic poses drawn with tackle_3d.py segment lengths, NOT simulation results. "
             "Head-position injury rates: tackler head position study (PubMed 29162618).", fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"tackle_techniques.{ext}"), dpi=110)
    print("saved", os.path.join(OUT, "tackle_techniques.pdf"))


if __name__ == "__main__":
    main()
