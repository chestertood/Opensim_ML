"""Drop-jump trial: c3d -> scale catelli_3dof_model.osim on static.c3d -> IK.

    python landing_ik.py s01_DJ_t1 58 1.65     # trial, mass kg, height m (participant_log.xlsx)

Out (outputs/): <sub>_scaled.osim, <trial>.trc, <trial>_grf.mot, <trial>_ik.mot
Lab is z-up, OpenSim is y-up -> rotate -90 deg about x.
"""
import os
import sys

import numpy as np
import opensim as osim

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_acl_landing")
OUT = os.path.join(HERE, "outputs")
IK_SETUP = os.path.join(DATA, "setup_IK_default.xml")  # landing_dataset.py swaps in a copy with student marker weights
ROT = osim.Rotation(-osim.SimTK_PI / 2, osim.CoordinateAxis(0))


def rotate(table):
    for i in range(table.getNumRows()):
        row = table.updRowAtIndex(i)
        for j in range(row.size()):
            row[j] = ROT.multiply(row[j])


def to_trc(c3d, name):
    """Markers -> <name>.trc, forces -> <name>_grf.mot (centre of pressure, moments in m)."""
    a = osim.C3DFileAdapter()
    a.setLocationForForceExpression(osim.C3DFileAdapter.ForceLocation_CenterOfPressure)
    t = a.read(c3d)
    markers, forces = a.getMarkersTable(t), a.getForcesTable(t)
    rotate(markers)
    rotate(forces)
    trc = os.path.join(OUT, name + ".trc")
    osim.TRCFileAdapter().write(markers, trc)
    ff = forces.flatten()
    for j, lab in enumerate(ff.getColumnLabels()):
        if lab[0] in "pm":  # mm -> m
            col = ff.updDependentColumnAtIndex(j)
            for i in range(col.size()):
                col[i] /= 1000.0
    osim.STOFileAdapter().write(ff, os.path.join(OUT, name + "_grf.mot"))
    return trc, markers.getIndependentColumn()


def plate_mass(sub):
    """Body mass (kg) from the static trial: mean vertical GRF of both plates / g (subject stands on both).
    participant_log weights can be off by up to ~7 kg (sub01: log 58, plates 65.1, also 64.6-65.2 kg in every
    still phase of its DJ trials), so the model is scaled to this. None if the subject was not on the plates."""
    c3d = os.path.join(DATA, "Kinematic_data", "Raw_c3d_files", sub, "static.c3d")
    a = osim.C3DFileAdapter()
    f = a.getForcesTable(a.read(c3d)).flatten()
    fz = sum(abs(f.getDependentColumn(f"f{k}_3").to_numpy()) for k in "12")  # lab z-up
    fz = fz[~np.isnan(fz)]
    return fz.mean() / 9.81 if len(fz) and fz.mean() > 200 else None


def scale(sub, mass, height):
    """mass = participant_log weight, used only if the static trial has no force-plate data (plate_mass)."""
    raw = os.path.join(DATA, "Kinematic_data", "Raw_c3d_files", sub)
    if not os.path.exists(os.path.join(raw, "static.c3d")):
        raise FileNotFoundError(f"{sub} has no static.c3d in the dataset, cannot scale")
    mass = plate_mass(sub) or mass
    trc, t = to_trc(os.path.join(raw, "static.c3d"), sub + "_static")
    model = os.path.join(OUT, sub + "_scaled.osim")
    # setup ships "##" placeholders for mass/height; ScaleTool height is in mm
    xml = open(os.path.join(DATA, "setup_scaling_default.xml")).read()
    xml = xml.replace("<mass>##", f"<mass>{mass}").replace("<height>##", f"<height>{height * 1000}")
    xml = xml.replace("<age>##", "<age>-1")  # age is unused by scaling
    setup = os.path.join(OUT, sub + "_setup_scale.xml")
    open(setup, "w").write(xml)
    tool = osim.ScaleTool(setup)
    tool.getGenericModelMaker().setModelFileName(os.path.join(DATA, "catelli_3dof_model.osim"))
    times = osim.ArrayDouble()
    times.append(t[0])
    times.append(t[-1])
    for step in (tool.getModelScaler(), tool.getMarkerPlacer()):  # paths resolve relative to the setup in OUT
        step.setMarkerFileName(os.path.basename(trc))
        step.setTimeRange(times)
        step.setOutputModelFileName(os.path.basename(model))
    tool.run()
    return model


CROP_PRE, CROP_POST = 0.4, 0.3  # s kept before IC / after the first contact ends (RRA lead-in 0.15 s + filter edges)


def landing_span(grf_file, fz_min=20.0):
    """(IC, end of first contact) from the raw plates of <trial>_grf.mot; no take-off (SLH) -> IC + 0.4 s."""
    tab = osim.TimeSeriesTable(grf_file)
    t = np.array(tab.getIndependentColumn())
    fz = sum(np.nan_to_num(tab.getDependentColumn(f"f{p}_2").to_numpy()) for p in "12")  # y = vertical
    on = t[np.argmax(fz > fz_min)]
    air = (t > on + 0.05) & (fz < fz_min)
    return on, (t[np.argmax(air)] if air.any() else on + 0.4)


def ik(trial, model, crop=False):
    """crop=True (batch.py): only the first landing +- margins, ~5x faster than the whole ~6 s trial.
    landing_dataset.py keeps the whole trial (its summary columns are whole-trial maxima)."""
    trc, t = to_trc(os.path.join(DATA, "Kinematic_data", "Raw_c3d_files", "sub" + trial[1:3], trial + ".c3d"), trial)
    t0, t1 = t[0], t[-1]
    if crop:
        on, off = landing_span(os.path.join(OUT, trial + "_grf.mot"))
        t0, t1 = max(t0, on - CROP_PRE), min(t1, off + CROP_POST)
    osim.Logger.setLevelString("warn")  # "info" prints every IK frame into the log
    tool = osim.InverseKinematicsTool(IK_SETUP)
    tool.set_model_file(model)
    tool.set_marker_file(trc)
    tool.setStartTime(t0)
    tool.setEndTime(t1)
    tool.set_output_motion_file(os.path.join(OUT, trial + "_ik.mot"))
    tool.set_results_directory(OUT)
    tool.run()


if __name__ == "__main__":
    trial, mass, height = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    os.makedirs(OUT, exist_ok=True)
    ik(trial, scale("sub" + trial[1:3], mass, height))
