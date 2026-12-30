"""Stage 1 batch: every subject's DJ + SLH trials -> RRA -> SO -> QC -> muscle strain, then one table for the stats.

    python batch.py                 # all subjects in data_acl_landing/meta/subjects.csv (resumes: done trials skipped)
    python batch.py sub01 sub02     # some subjects
    python batch.py collect         # only rebuild outputs/stage1_*.csv from finished trials

Per subject : fetch_dj.py get (if no c3d yet) -> scale (plate mass) -> IK for each trial
Per trial   : muscle_forces.py GRF_ONLY -> rra.py -> muscle_forces.py (RRA kinematics) -> so_qc.py -> muscle_strain.py
Logs        : outputs/logs/<trial>.log; a failing trial is logged and skipped, the batch goes on.
Out         : outputs/stage1_muscles.csv (one row per trial x muscle + subject info + QC flags), stage1_qc.csv
QC is per LEG: usable_r / usable_l = shared checks (pelvis residuals, RRA kinematics) + the reserves of that leg only.
              stage1_qc.csv usable = both legs pass; stage1_muscles.csv / dl_meta.csv usable = the leg of that row.
"""
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
RAW = os.path.join(HERE, "data_acl_landing", "Kinematic_data", "Raw_c3d_files")
SUBJ = pd.read_csv(os.path.join(HERE, "data_acl_landing", "meta", "subjects.csv"))
TASKS = ("DJ",)  # DL paper: drop jump only. SLH (single-leg hop, stick landing) also works: add "SLH" later
LEG_FLAGS = ["usable_r", "usable_l", "usable_strict_r", "usable_strict_l"]
WORKERS = int(os.environ.get("WORKERS", 7))  # 8 cores; each OpenSim run is single-threaded


def run(log, *args, **env):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(args)} {env or ''}\n")
        f.flush()
        r = subprocess.run([sys.executable, *args], cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                           env={**os.environ, **env})
    if r.returncode:
        raise RuntimeError(f"{args[0]} exit {r.returncode}")


def subject(sub):
    row = SUBJ[SUBJ["sub"] == sub].iloc[0]
    log = os.path.join(OUT, "logs", sub + ".log")
    for task in TASKS:
        if not glob.glob(os.path.join(RAW, sub, f"*_{task}_*.c3d")):
            run(log, "fetch_dj.py", "get", "s" + sub[3:], TASK=task)
    code = (f"import landing_ik as L; m = L.scale('{sub}', {row.mass_kg}, {row.height_m}); "
            f"[L.ik(t, m, crop=True) for t in {trials(sub)!r} if not __import__('os').path.exists(L.OUT + '/' + t + '_ik.mot')]")
    try:
        run(log, "-c", code)
    except RuntimeError as e:
        return [(sub, "-", f"scale/IK: {e}")]
    status = []
    for t in trials(sub):
        # window.csv = made by the absorption-phase version; older results (no window.csv) are redone
        if all(os.path.exists(os.path.join(OUT, "so_" + t, f)) for f in ("muscle_summary.csv", "window.csv")):
            status.append((sub, t, "done before"))
            continue
        tlog = os.path.join(OUT, "logs", t + ".log")
        try:
            run(tlog, "muscle_forces.py", t, sub, GRF_ONLY="1")
            run(tlog, "rra.py", t, sub)
            run(tlog, "muscle_forces.py", t, sub)
            run(tlog, "so_qc.py", t, sub)
            run(tlog, "muscle_strain.py", t, sub)
            prune(t)
            status.append((sub, t, "ok"))
        except RuntimeError as e:
            status.append((sub, t, str(e)))
        print(*status[-1], flush=True)
    return status


def prune(t):
    """~30 -> ~8 MB per trial (x ~770 trials, inside OneDrive): drop what the stats never read."""
    junk = [os.path.join(OUT, t + ".trc")]  # regenerable from the c3d
    junk += glob.glob(os.path.join(OUT, "rra_" + t, t + "_*"))
    junk += [os.path.join(OUT, "so_" + t, f"{t}_StaticOptimization_controls.xml"), os.path.join(OUT, "so_" + t, f"{t}_so_states.sto")]
    keep = ("_Actuation_force.sto", "_rra_q_1000Hz.mot", "_grf_named.mot")
    for f in junk:
        if os.path.exists(f) and not (os.path.basename(os.path.dirname(f)).startswith("rra_") and f.endswith(keep)):
            os.remove(f)


def trials(sub):
    return sorted(os.path.basename(f)[:-4] for task in TASKS for f in glob.glob(os.path.join(RAW, sub, f"*_{task}_*.c3d")))


def collect():
    mus, qc = [], []
    for d in sorted(glob.glob(os.path.join(OUT, "so_s*"))):
        t = os.path.basename(d)[3:]
        if t.split("_")[1] not in TASKS or not os.path.exists(os.path.join(d, "muscle_summary.csv")):
            continue
        so = pd.read_csv(os.path.join(d, "so_qc.csv"))
        rra = pd.read_csv(os.path.join(OUT, "rra_" + t, "rra_qc.csv")).iloc[0]
        checks = so[so.kind != "saturation"]
        q = dict(trial=t, so_pass=bool(checks.ok.dropna().astype(bool).all()),
                 so_pass_guide=bool(checks.ok_guide.dropna().astype(bool).all()),
                 so_failed_frames=int(so[so.kind == "failed frames"].peak.iloc[0]),
                 so_fail_items=";".join(checks[checks.ok == False].item),  # noqa: E712 (NaN rows excluded)
                 max_saturation=so[so.kind == "saturation"].peak.max(),
                 rra_kin_change_deg=rra.max_kin_change_deg, rra_kin_coord=rra.max_kin_change_coord,
                 rra_kin_ok=bool(rra.kin_ok))
        for s, other in ("rl", "lr"):  # a weak leg must not reject the other one
            c = checks[~checks["item"].str.endswith("_" + other)]
            q[f"usable_{s}"] = bool(c.ok_guide.dropna().astype(bool).all()) and q["rra_kin_ok"]
            q[f"usable_strict_{s}"] = bool(c.ok.dropna().astype(bool).all()) and q["rra_kin_ok"]
        qc.append(q)
        mus.append(pd.read_csv(os.path.join(d, "muscle_summary.csv")))
    if not qc:
        return print("nothing finished yet")
    qc = pd.DataFrame(qc)
    qc["sub"] = "sub" + qc.trial.str[1:3]
    qc["task"] = qc.trial.str.split("_").str[1]
    qc["fatigued"] = qc.trial.str.contains("_f_")
    qc["landing_leg"] = qc.trial.str.extract(r"_SLH_(?:f_)?([rl])_")[0].fillna("both")  # SLH: the hop leg
    qc["usable"] = qc.so_pass_guide & qc.rra_kin_ok  # residual moments by OpenSim guide (so_qc.py)
    qc["usable_strict"] = qc.so_pass & qc.rra_kin_ok  # all Hicks 2015: sensitivity analysis
    qc.to_csv(os.path.join(OUT, "stage1_qc.csv"), index=False)
    m = pd.concat(mus).merge(qc[["trial", "sub", "task", "fatigued", "landing_leg"] + LEG_FLAGS], on="trial").merge(SUBJ, on="sub")
    m["side"] = m.muscle.str[-1]
    for k in ("usable", "usable_strict"):  # flag of the leg this muscle belongs to
        m[k] = m[f"{k}_r"].where(m.side == "r", m[f"{k}_l"])
    m = m.drop(columns=LEG_FLAGS)
    # limb role: ACL group -> injured / uninjured leg; controls -> the leg they fatigued (matched) / other
    ref_leg = m.acl_leg.where(m.group == "ACL", m.fatigued_leg)
    m["limb"] = (m.side == ref_leg).map({True: "index", False: "contralateral"})
    m.to_csv(os.path.join(OUT, "stage1_muscles.csv"), index=False)
    print(f"{len(qc)} trials from {qc['sub'].nunique()} subjects; usable legs r {int(qc.usable_r.sum())} + l {int(qc.usable_l.sum())}, "
          f"both legs {int(qc.usable.sum())} (strict {int(qc.usable_strict.sum())}) "
          f"(SO pass {int(qc.so_pass.sum())}, RRA kinematics ok {int(qc.rra_kin_ok.sum())})")


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    if sys.argv[1:] != ["collect"]:
        subs = sys.argv[1:] or list(SUBJ["sub"])
        with ThreadPoolExecutor(WORKERS) as ex:
            for st in ex.map(subject, subs):
                pd.DataFrame(st, columns=["sub", "trial", "status"]).to_csv(
                    os.path.join(OUT, "logs", "status.csv"), mode="a", index=False,
                    header=not os.path.exists(os.path.join(OUT, "logs", "status.csv")))
    collect()
