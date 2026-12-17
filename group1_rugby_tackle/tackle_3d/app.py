"""Demo: set up a tackle, get the surrogate's prediction of the ball carrier's loads and risk, instantly.

Uses the best model per target saved by train_models.py (outputs/ml2/models/<target>.joblib) and the reference
tolerances of add_risk_flags.py. Simulator world, calibrated to one tackle-bag benchmark: relative risk, not injury.
Run:  streamlit run app.py
"""
import glob
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import add_risk_flags as ARF
import explain as E

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = {"head_g": "Head acceleration (g)", "hic15": "HIC15", "bric": "BrIC", "neck_nij": "Neck Nij",
          "contact_total_N": "Total contact (N)", "contact_shoulder_N": "Shoulder (N)", "contact_chest_N": "Chest (N)",
          "contact_thigh_knee_N": "Thigh / knee (N)", "contact_head_N": "Head contact (N)"}

st.set_page_config(page_title="Rugby tackle load predictor", page_icon=":material/sports_rugby:", layout="wide")


@st.cache_resource(max_entries=1)
def load_models():
    paths = sorted(glob.glob(os.path.join(HERE, "outputs", "ml2", "models", "*.joblib")))
    return {os.path.splitext(os.path.basename(p))[0]: joblib.load(p) for p in paths}


def predict(models, carrier, tacklers):
    row, cs = E.feature_row(carrier, tacklers)
    if any(np.isnan(cs)):
        return None, cs
    return {t: float(m["model"].predict(pd.DataFrame([row]).reindex(columns=m["features"]))[0]) for t, m in models.items()}, cs


st.title("Rugby tackle load predictor")
st.caption("ML surrogate of the OpenSim 3D tackle simulation. Ball carrier's view. Relative risk ranking, not an injury prediction.")

models = load_models()
if not models:
    st.error("Run clean_data.py and train_models.py first: no models in outputs/ml2/models.", title="No trained models")
    st.stop()

with st.sidebar:
    st.header("Ball carrier")
    carrier = dict(height=st.slider("Height (m)", 1.65, 1.95, 1.85, 0.01), mass=st.slider("Mass (kg)", 60, 125, 95),
                   speed=st.slider("Running speed (m/s)", 1.0, 8.0, 4.0, 0.1), lean=st.slider("Trunk lean (deg)", 0, 20, 10),
                   arms=st.slider("Arm angle (deg)", 0, 60, 20))
    n = st.segmented_control("Number of tacklers", [1, 2, 3], default=1, required=True, key="n")

tacklers = []
cols = st.columns(n)
for j, col in enumerate(cols, 1):
    with col.container(border=True):
        st.subheader(f"Tackler {j}")
        tech = st.selectbox("Technique", E.TECHNIQUES, key=f"tech{j}")
        t = dict(technique=tech,
                 head_pos=st.segmented_control("Head position", ["beside", "front"], default="beside", required=True, key=f"hp{j}",
                                               help="beside = correct technique (head to the side of the carrier)"),
                 angle=st.slider("Attack direction (deg)", 0, 355, 0 if j == 1 else 90 * j, 5, key=f"ang{j}",
                                 help="0 = head-on, 90 = carrier's left, 180 = from behind, 270 = right"),
                 speed=st.slider("Speed (m/s)", 2.0, 7.0, 5.0, 0.1, key=f"sp{j}"),
                 height=st.slider("Height (m)", 1.65, 1.95, 1.80, 0.01, key=f"h{j}"),
                 mass=st.slider("Mass (kg)", 60, 125, 90, key=f"m{j}"))
        if tech == "free":
            t["lean"] = st.slider("Trunk lean (deg)", 0, 45, 25, key=f"le{j}")
            t["arms"] = st.slider("Arm angle (deg)", 0, 90, 60, key=f"ar{j}")
        if j > 1:
            t["delay"] = st.slider("Arrives later by (s)", 0.0, 0.15, 0.0, 0.01, key=f"de{j}")
        tacklers.append(t)

pred, cs = predict(models, carrier, tacklers)
if pred is None:
    bad = [j + 1 for j, c in enumerate(cs) if np.isnan(c)]
    st.warning(f"Tackler {', '.join(map(str, bad))} is slower than the carrier and can't reach him from that direction. "
               "Raise the speed or change the direction.", title="Unreachable direction")
    st.stop()

st.subheader("Predicted loads on the ball carrier")
with st.container(horizontal=True):
    for t in [k for k in LABELS if k in pred]:
        v = pred[t]
        st.metric(LABELS[t], f"{v:,.0f}" if v >= 100 else f"{v:.2f}", border=True)

st.subheader("Risk vs reference tolerance")
risk = pd.DataFrame([dict(region=r, criterion=col, injury=inj, ratio=pred[col] / (ref * cal))
                     for r, (col, ref, inj, cal) in ARF.REGIONS.items() if col in pred])
st.dataframe(risk, hide_index=True, alt="Predicted load divided by its reference tolerance, per body region",
             column_config={"ratio": st.column_config.ProgressColumn("Load / tolerance", min_value=0.0, max_value=2.0,
                                                                     format="%.2f", help=">= 1 = above the reference value"),
                            "criterion": "Criterion", "injury": "Reference injury", "region": "Region"})
flag = risk[risk.ratio >= 1]
if len(flag):
    st.warning(", ".join(flag.region), title="Above the reference tolerance", icon=":material/warning:")
else:
    st.success("No region above its reference tolerance.", icon=":material/check_circle:")

st.subheader("Same tackle from every direction")
target = st.segmented_control("Load", [k for k in LABELS if k in pred], default="contact_shoulder_N", required=True,
                              format_func=LABELS.get)
sweep = []
for a in range(0, 360, 10):
    p, c = predict({target: models[target]}, carrier, [dict(tacklers[0], angle=a)] + tacklers[1:])
    sweep.append(dict(direction=a, value=None if p is None else p[target]))
st.line_chart(pd.DataFrame(sweep), x="direction", y="value", x_label="Tackler 1 attack direction (deg, 0 = head-on)",
              y_label=LABELS[target], alt=f"{LABELS[target]} predicted for tackler 1 coming from 0 to 350 degrees")
st.caption(f"Models: {', '.join(sorted({m['name'] for m in models.values()}))}. Trained on "
           f"{os.path.basename(sorted(glob.glob(os.path.join(HERE, 'outputs', 'clean', '*_clean.csv')))[-1])}. "
           "Gaps = directions tackler 1 cannot reach.")
