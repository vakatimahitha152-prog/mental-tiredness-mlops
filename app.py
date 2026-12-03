"""Streamlit production app: live inference, model lineage, drift monitoring."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import monitor_drift as md  # noqa: E402
from src.utils import add_engineered_features, feature_columns, load_params  # noqa: E402

P = load_params()
NUM_COLS, CAT_COLS = feature_columns(P)
st.set_page_config(page_title="Mental Tiredness Predictor", page_icon="🧠", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / P["paths"]["champion_path"])


def band(score: float) -> tuple[str, str]:
    if score < 15:
        return "Low", "🟢"
    if score < 30:
        return "Moderate", "🟡"
    if score < 45:
        return "High", "🟠"
    return "Severe", "🔴"


# (min, max, default, step) taken from the training data ranges
SLIDERS = {
    "number_of_decisions_made": (60, 180, 120, 1), "context_switch_count": (0, 25, 8, 1),
    "notifications_received": (20, 110, 65, 1), "screen_time_min": (20.0, 900.0, 300.0, 5.0),
    "deep_work_min": (0.0, 320.0, 95.0, 5.0), "task_complexity_avg": (1.0, 10.0, 5.5, 0.1),
    "caffeine_mg": (0.0, 450.0, 130.0, 5.0), "break_frequency": (0, 14, 4, 1),
    "sleep_hours": (3.0, 11.0, 7.0, 0.1), "deep_sleep_pct": (0.0, 45.0, 19.0, 0.5),
    "hydration_l": (0.3, 4.6, 1.9, 0.05), "noise_level_db": (20.0, 90.0, 48.0, 0.5),
    "temperature_c": (15.0, 35.0, 23.0, 0.5), "workload_score": (1.0, 10.0, 5.7, 0.1),
}

st.title("🧠 Mental Tiredness Score Predictor")
tab_pred, tab_lineage, tab_drift = st.tabs(["🔮 Live Inference", "📊 Model Lineage", "🛡️ Data Drift"])

# ------------------------------------------------------------------ inference
with tab_pred:
    if not (ROOT / P["paths"]["champion_path"]).exists():
        st.error("No trained model found. Run `dvc repro` first.")
    else:
        model = load_model()
        with st.form("predict"):
            c1, c2, c3 = st.columns(3)
            vals = {}
            for i, (k, (lo, hi, dflt, step)) in enumerate(SLIDERS.items()):
                with (c1, c2, c3)[i % 3]:
                    vals[k] = st.slider(k.replace("_", " ").title(), lo, hi, dflt, step)
            d1, d2, d3 = st.columns(3)
            vals["mood"] = d1.selectbox("Mood", ["Happy", "Neutral", "Low"])
            vals["work_type"] = d2.selectbox("Work type", ["Office", "Remote", "Student", "Manual"])
            vals["work_environment"] = d3.selectbox("Work environment", ["Quiet", "Moderate Noise", "Noisy"])
            go = st.form_submit_button("Predict tiredness", type="primary")
        if go:
            X = add_engineered_features(pd.DataFrame([vals]))[NUM_COLS + CAT_COLS]
            score = float(model.predict(X)[0])
            score_disp = max(0.0, score)
            label, icon = band(score_disp)
            m1, m2 = st.columns(2)
            m1.metric("Predicted mental tiredness score", f"{score_disp:.1f}")
            m2.metric("Level", f"{icon} {label}")
            md.log_prediction(vals, score_disp, P)
            st.caption("Prediction logged for drift monitoring.")

# ------------------------------------------------------------------ lineage
with tab_lineage:
    rep = ROOT / P["paths"]["reports_dir"]
    if (rep / "model_comparison.csv").exists():
        sel = json.loads((rep / "model_selection.json").read_text())
        st.subheader(f"Champion: {sel['champion']}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Validation R²", f"{sel['val_r2']:.3f}")
        c2.metric("Overfit gap", f"{sel['gap']:.3f}")
        c3.metric("Latency (ms)", f"{sel['latency_ms']:.2f}")
        c4.metric("Size (MB)", f"{sel['size_mb']:.3f}")
        if (rep / "metrics.json").exists():
            mt = json.loads((rep / "metrics.json").read_text())
            st.write(f"**Held-out test set:** R² = {mt['test_r2']:.3f} · RMSE = {mt['test_rmse']:.2f} · "
                     f"MAE = {mt['test_mae']:.2f}")
        st.dataframe(pd.read_csv(rep / "model_comparison.csv").round(4))
        st.json(sel["rules"])
    else:
        st.info("Run `dvc repro` to generate model reports.")

# ------------------------------------------------------------------ drift
with tab_drift:
    logs = md.load_logs(P)
    st.write(f"Logged predictions: **{len(logs)}** (need ≥ {P['monitoring']['min_rows']} to test drift)")
    b1, b2, b3 = st.columns(3)
    if b1.button("Generate healthy sample traffic"):
        md.write_sample_logs(P, drift=False)
        st.rerun()
    if b2.button("Simulate drifted traffic"):
        md.write_sample_logs(P, drift=True)
        st.rerun()
    run = b3.button("Run drift detection", type="primary")
    if run:
        if len(logs) < P["monitoring"]["min_rows"]:
            st.warning("Not enough logged traffic yet.")
        else:
            res = md.detect_drift(pd.read_csv(ROOT / P["data"]["train_path"]), logs, P)
            md.write_reports(res, P)
            (st.error if res["dataset_drift"] else st.success)(
                f"{res['n_drifted']}/{res['n_features']} features drifted ({res['drift_share']:.0%}) — "
                + ("DATASET DRIFT" if res["dataset_drift"] else "distribution healthy"))
            st.dataframe(pd.DataFrame(res["features"]).T[["type", "test", "statistic", "p_value", "drifted"]])
