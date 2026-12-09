"""Animate outputs/tackle_states.sto (from tackle_2person.py) as side-view stick figures -> outputs/tackle.gif.
No OpenSim GUI needed. Run-up and aftermath play in real time, the 0.5 s around contact in 10x slow motion.
Run:  python animate_tackle.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import opensim as osim  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from tackle_2person import ANKLE_H, APPROACH, OUT, PEOPLE, SEG  # noqa: E402

osim.Logger.setLevelString("warn")
FPS = 25
SLOW = (APPROACH - 0.1, APPROACH + 0.4, 10)  # start, end (s), slow-motion factor
COLORS = ("tab:blue", "tab:red")


def frame_times(t_end):
    a, b, k = SLOW
    step = 1 / FPS
    return np.concatenate([np.arange(0, a, step), np.arange(a, b, step / k), np.arange(b, t_end, step)])


def main():
    model = osim.Model(os.path.join(OUT, "tackle.osim"))
    state = model.initSystem()
    table = osim.TimeSeriesTable(os.path.join(OUT, "tackle_states.sto"))
    times = np.array(table.getIndependentColumn())
    labels = list(table.getColumnLabels())
    coords = [(labels.index(f"{c.getAbsolutePathString()}/value"), c) for c in model.getCoordinateSet()]
    bodies = model.getBodySet()

    def points(row):
        """Per person: leg chain toe-ankle-knee-hip-neck, arm chain shoulder-elbow-hand, head centre."""
        for i, c in coords:
            c.setValue(state, row[i], False)
        model.realizePosition(state)
        out = []
        for (name, H, *_), facing in zip(PEOPLE, (1, -1)):
            def p(b, x=0.0, y=0.0):
                v = bodies.get(f"{name}_{b}").findStationLocationInGround(state, osim.Vec3(x, y, 0))
                return [v.get(0), v.get(1)]
            L = {s: f * H for s, (_, f) in SEG.items()}
            leg = [p("foot", 0.75 * L["foot"] * facing, -ANKLE_H * H), p("foot"), p("shank"), p("thigh"), p("head")]
            arm = [p("uarm"), p("farm"), p("farm", 0, -L["farm"])]
            out.append((np.array(leg), np.array(arm), p("head", 0, 0.5 * L["head"])))
        return out

    ts = frame_times(times[-1])
    idx = np.minimum(np.searchsorted(times, ts), len(times) - 1)
    frames = [points(table.getRowAtIndex(int(i))) for i in idx]

    fig, ax = plt.subplots(figsize=(9, 4))
    legs = [ax.plot([], [], "-o", lw=4, color=c, ms=4)[0] for c in COLORS]
    arms = [ax.plot([], [], "-o", lw=3, color=c, ms=3, alpha=0.7)[0] for c in COLORS]
    heads = [plt.Circle((0, 0), 0.10, color=c) for c in COLORS]
    for h in heads:
        ax.add_patch(h)
    ax.axhline(0, color="0.4", lw=1)
    ax.set_aspect("equal")
    txt = ax.text(0.01, 0.95, "", transform=ax.transAxes, va="top")
    ax.legend(legs, [f"{n}: {H * 100:.0f} cm, {m:.0f} kg" for n, H, m, *_ in PEOPLE], loc="upper right")

    def draw(k):
        f = frames[k]
        for lg, am, h, (leg, arm, head) in zip(legs, arms, heads, f):
            lg.set_data(leg[:, 0], leg[:, 1])
            am.set_data(arm[:, 0], arm[:, 1])
            h.center = head
        xs = [leg[3, 0] for leg, _, _ in f]  # hips
        mid, half = np.mean(xs), max(3.0, abs(xs[0] - xs[1]) / 2 + 1.5)  # camera follows, zooms in as they close
        ax.set_xlim(mid - half, mid + half)
        ax.set_ylim(-0.2, 2.4)
        slow = SLOW[0] <= ts[k] < SLOW[1]
        txt.set_text(f"t = {ts[k]:.2f} s" + ("   SLOW MOTION x10" if slow else "") + ("   contact" if abs(ts[k] - APPROACH) < 0.1 else ""))
        return [*legs, *arms, *heads, txt]

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / FPS)
    path = os.path.join(OUT, "tackle.gif")
    anim.save(path, writer=PillowWriter(fps=FPS))
    print(f"Saved {path} ({len(frames)} frames, ~{len(frames) / FPS:.0f} s)")


if __name__ == "__main__":
    main()
