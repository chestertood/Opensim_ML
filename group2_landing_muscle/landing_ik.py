"""Drop-jump trial: c3d -> scale catelli_3dof_model.osim on static.c3d -> IK.

    python landing_ik.py s01_DJ_t1 58 1.65     # trial, mass kg, height m (participant_log.xlsx)

Out (outputs/): <sub>_scaled.osim, <trial>.trc, <trial>_grf.mot, <trial>_ik.mot
Lab is z-up, OpenSim is y-up -> rotate -90 deg about x.
"""
import os
import sys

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


def scale(sub, mass, height):
    raw = os.path.join(DATA, "Kinematic_data", "Raw_c3d_files", sub)
    if not os.path.exists(os.path.join(raw, "static.c3d")):
        raise FileNotFoundError(f"{sub} has no static.c3d in the dataset, cannot scale")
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


def ik(trial, model):
    trc, t = to_trc(os.path.join(DATA, "Kinematic_data", "Raw_c3d_files", "sub" + trial[1:3], trial + ".c3d"), trial)
    tool = osim.InverseKinematicsTool(IK_SETUP)
    tool.set_model_file(model)
    tool.set_marker_file(trc)
    tool.setStartTime(t[0])
    tool.setEndTime(t[-1])
    tool.set_output_motion_file(os.path.join(OUT, trial + "_ik.mot"))
    tool.set_results_directory(OUT)
    tool.run()


if __name__ == "__main__":
    trial, mass, height = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    os.makedirs(OUT, exist_ok=True)
    ik(trial, scale("sub" + trial[1:3], mass, height))
