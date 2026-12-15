"""Rugby union pitch as an OpenSim environment: grass, line markings, goal posts, and a ground contact plane.

Dimensions: World Rugby Law 1 (field of play 100 m try line to try line x 70 m wide, in-goal 10 m here
(law: 6-22 m), posts 5.6 m apart, crossbar 3.0 m high, posts 3.4 m minimum, 16 m used here).
Axes: OpenSim y = up, x = along the pitch (try line to try line), z = across. Centre spot at (0, 0, CENTER_Z).
Lines are visual only; contact is one flat ContactHalfSpace ("floor") at y = 0.

Use from a tackle model:   from rugby_field import add_field;  add_field(model)
Run alone:  python rugby_field.py  -> outputs/rugby_field.osim (visual only, for the GUI) + rugby_field.png
"""
import os

import opensim as osim

LENGTH, WIDTH, IN_GOAL = 100.0, 70.0, 10.0   # m
POST_GAP, BAR_H, POST_H, POST_R = 5.6, 3.0, 16.0, 0.08
LINE_W = 0.10                                # m painted line width
GRASS, WHITE, POST = (0.20, 0.55, 0.20), (1.0, 1.0, 1.0), (0.95, 0.95, 0.95)
CENTER_Z = -20.0                             # m: pitch shifted so it sits on the OpenSim GUI floor disc
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def _put(model, name, geom, x, y, z, color):
    """Attach geom to ground at (x, y, z) through its own offset frame."""
    f = osim.PhysicalOffsetFrame(name, model.getGround(), osim.Transform(osim.Vec3(x, y, z + CENTER_Z)))
    model.addComponent(f)
    geom.setColor(osim.Vec3(*color))
    f.attachGeometry(geom)


def lines():
    """(name, x centre, z centre, x half-length, z half-length) of every marking."""
    L, W, h = LENGTH / 2, WIDTH / 2, LINE_W / 2
    out = [("touch_l", 0, -W, L + IN_GOAL, h), ("touch_r", 0, W, L + IN_GOAL, h)]
    for x, n in ((0, "halfway"), (L, "try_a"), (-L, "try_b"), (L - 22, "22_a"), (-L + 22, "22_b"),
                 (L + IN_GOAL, "dead_a"), (-L - IN_GOAL, "dead_b")):
        out.append((n, x, 0, h, W))
    for x, n in ((10, "10_a"), (-10, "10_b")):          # 10 m lines: dashed, 2 m on / 2 m off
        out += [(f"{n}_{k}", x, z, h, 1.0) for k, z in enumerate(range(-33, 34, 4))]
    return out


def add_field(model, contact=True):
    """Grass + markings + posts (visual) and, if contact, the 'floor' half-space. Returns the floor geometry or None."""
    L = LENGTH / 2 + IN_GOAL
    _put(model, "grass", osim.Brick(osim.Vec3(L + 3, 0.005, WIDTH / 2 + 3)), 0, -0.006, 0, GRASS)
    for n, x, z, hx, hz in lines():
        _put(model, f"line_{n}", osim.Brick(osim.Vec3(hx, 0.001, hz)), x, 0.0005, z, WHITE)
    for s, x in (("a", LENGTH / 2), ("b", -LENGTH / 2)):
        for k, z in enumerate((-POST_GAP / 2, POST_GAP / 2)):
            _put(model, f"post_{s}{k}", osim.Cylinder(POST_R, POST_H / 2), x, POST_H / 2, z, POST)
        bar = osim.Cylinder(POST_R, POST_GAP / 2)        # cylinder axis = local y, turn it to z
        f = osim.PhysicalOffsetFrame(f"bar_{s}", model.getGround(),
                                     osim.Transform(osim.Rotation(1.5708, osim.Vec3(1, 0, 0)), osim.Vec3(x, BAR_H, CENTER_Z)))
        model.addComponent(f)
        bar.setColor(osim.Vec3(*POST))
        f.attachGeometry(bar)
    if not contact:   # viewing file: the GUI draws a half-space as a big grey disc whatever its Appearance says
        return None
    floor = osim.ContactHalfSpace(osim.Vec3(0), osim.Vec3(0, 0, -1.5708), model.getGround(), "floor")
    floor.upd_Appearance().set_visible(False)
    model.addContactGeometry(floor)
    return floor


def preview(path):
    """Top view drawn back from the .osim's own frames, to check the geometry landed where intended."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    m = osim.Model(path)
    s = m.initSystem()
    fig, ax = plt.subplots(figsize=(12, 7.5))
    for f in m.getComponentsList():
        if not isinstance(f, osim.Frame) or f.getName() == "ground":
            continue
        frame = osim.PhysicalOffsetFrame.safeDownCast(f)
        if frame is None or frame.getPropertyByName("attached_geometry").size() == 0:
            continue
        p = frame.getPositionInGround(s)
        g = frame.get_attached_geometry(0)
        b = osim.Brick.safeDownCast(g)
        x, z = p.get(0), p.get(2)
        if b:
            hx, hz = b.get_half_lengths().get(0), b.get_half_lengths().get(2)
            c = "#3a8c3a" if f.getName() == "grass" else "white"
            ax.add_patch(Rectangle((x - hx, z - hz), 2 * hx, 2 * hz, color=c, zorder=0 if c != "white" else 1))
        else:
            ax.plot(x, z, "o", color="gold", ms=5, zorder=2)   # posts / crossbar centres
    ax.set_xlim(-65, 65)
    ax.set_ylim(CENTER_Z - 40, CENTER_Z + 40)
    ax.set_aspect("equal")
    ax.set_xlabel("x along pitch (m)")
    ax.set_ylabel("z across pitch (m)")
    ax.set_title("rugby_field.osim, top view (gold = goal posts)")
    out = path.replace(".osim", ".png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    model = osim.Model()
    model.setName("rugby_field")
    add_field(model, contact=False)
    model.finalizeConnections()
    path = os.path.join(OUT, "rugby_field.osim")
    model.printToXML(path)
    n = sum(1 for _ in model.getComponentsList())
    assert len(lines()) == 2 + 7 + 2 * 17, "line count changed"
    print("saved", path, f"({n} components)")
    print("saved", preview(path))
