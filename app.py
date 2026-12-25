import json
from pathlib import Path

import joblib
import streamlit as st
from lime.lime_text import LimeTextExplainer

from utils import clean_text

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

MODELS_DIR = Path("models")
CLASS_NAMES = ["Fake", "Real"]

TRACKS = {
    "Track 2: Nigerian News": {
        "metrics_file": MODELS_DIR / "ng_metrics.json",
        "models": {
            "Logistic Regression": ("ng_logreg", MODELS_DIR / "ng_logreg_pipeline.joblib"),
            "Linear SVM": ("ng_linear_svm", MODELS_DIR / "ng_linear_svm_pipeline.joblib"),
        },
        "placeholder": "Paste a Nigerian news headline or article here...",
    },
    "Track 1: Global News (ISOT)": {
        "metrics_file": MODELS_DIR / "metrics.json",
        "models": {
            "Logistic Regression": ("logreg", MODELS_DIR / "logreg_pipeline.joblib"),
            "Linear SVM": ("linear_svm", MODELS_DIR / "linear_svm_pipeline.joblib"),
        },
        "placeholder": "Paste a global news headline or article here...",
    },
}


@st.cache_resource
def load_pipeline(path_str: str):
    return joblib.load(path_str)


@st.cache_data
def load_metrics(path_str: str):
    p = Path(path_str)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


st.title("📰 Fake News Detection System")
st.caption("NLP + Machine Learning with LIME Explainability")

# Sidebar controls
st.sidebar.header("Configuration")
selected_track_name = st.sidebar.selectbox("Select Dataset Track", list(TRACKS.keys()))
track_cfg = TRACKS[selected_track_name]

selected_model_name = st.sidebar.selectbox("Select Model", list(track_cfg["models"].keys()))
metric_key, model_path = track_cfg["models"][selected_model_name]

# Show saved metrics in sidebar
metrics_data = load_metrics(str(track_cfg["metrics_file"]))
if metrics_data and metric_key in metrics_data.get("models", {}):
    m = metrics_data["models"][metric_key]
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Metrics (Test Set)")
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%")
    col2.metric("F1 Score", f"{m['f1']:.3f}")
    col3, col4 = st.sidebar.columns(2)
    col3.metric("Precision", f"{m['precision']:.3f}")
    col4.metric("Recall", f"{m['recall']:.3f}")
    st.sidebar.caption(f"Rows after dedup: {metrics_data.get('dataset_rows_after_dedup', 'N/A')}")
else:
    st.sidebar.warning("Metrics file not found. Run the training script first.")

# Main input area
user_text = st.text_area(
    "Enter a news headline or article to analyze:",
    height=150,
    placeholder=track_cfg["placeholder"],
)

if st.button("Analyze News", type="primary"):
    if not user_text.strip():
        st.warning("Please paste some text first.")
    elif not model_path.exists():
        st.error(f"Model file not found: `{model_path}`. Run the training script for this track first.")
    else:
        pipeline = load_pipeline(str(model_path))
        cleaned = clean_text(user_text)

        probs = pipeline.predict_proba([cleaned])[0]
        pred_idx = int(probs.argmax())
        pred_label = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx]) * 100

        st.markdown("---")
        c1, c2 = st.columns(2)
        if pred_label == "Real":
            c1.success(f"### Prediction: **{pred_label} News**")
        else:
            c1.error(f"### Prediction: **{pred_label} News**")
        c2.metric("Confidence", f"{confidence:.1f}%")

        st.write(f"**Probabilities:** Fake: `{probs[0]*100:.1f}%` | Real: `{probs[1]*100:.1f}%`")

        # LIME explanation
        with st.spinner("Generating LIME explanation..."):
            explainer = LimeTextExplainer(class_names=CLASS_NAMES)
            exp = explainer.explain_instance(
                cleaned,
                pipeline.predict_proba,
                num_features=10,
                num_samples=500,
            )
            st.subheader("Why did the model predict this? (LIME)")
            html = exp.as_html()
            html = f"<div style='background-color: white; padding: 12px; border-radius: 8px;'>{html}</div>"
            st.iframe(html, height=420)