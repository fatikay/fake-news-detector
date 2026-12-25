import json
from pathlib import Path

import joblib
import streamlit as st
from lime.lime_text import LimeTextExplainer

from utils import clean_text

st.set_page_config(
    page_title="Fake News Detector | NLP + LIME",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern dashboard styling
st.markdown(
    """
    <style>
        /* Main container spacing */
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1100px;
        }
        /* Hero header card */
        .hero-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f3460 100%);
            padding: 2rem 2.2rem;
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.15);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            margin-bottom: 0.8rem;
        }
        .hero-title {
            color: #f8fafc;
            font-size: 2.2rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            color: #cbd5e1;
            font-size: 1rem;
            margin: 0;
        }
        /* Prediction result cards */
        .result-card {
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            margin: 0.6rem 0 1rem 0;
            border: 1px solid rgba(255,255,255,0.12);
        }
        .result-real {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(5, 150, 105, 0.08));
            border-left: 5px solid #10b981;
        }
        .result-fake {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.18), rgba(185, 28, 28, 0.08));
            border-left: 5px solid #ef4444;
        }
        .result-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #cbd5e1;
            margin-bottom: 0.2rem;
        }
        .result-verdict {
            font-size: 1.8rem;
            font-weight: 800;
            margin: 0;
        }
        /* Sidebar metric boxes */
        div[data-testid="stMetric"] {
            background-color: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 10px 12px;
            border-radius: 10px;
        }
        /* Text area styling */
        .stTextArea textarea {
            border-radius: 12px !important;
            border: 1px solid rgba(255, 255, 255, 0.15) !important;
            font-size: 1rem !important;
        }
        /* Primary button */
        div.stButton > button[kind="primary"] {
            border-radius: 10px;
            font-weight: 700;
            padding: 0.55rem 1.4rem;
            border: none;
            box-shadow: 0 4px 14px rgba(239, 68, 68, 0.25);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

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
        "samples": [
            "Government introduces N5,000 fine for speaking pidgin in public",
            "INEC releases official timetable for the 2027 general elections",
        ],
    },
    "Track 1: Global News (ISOT)": {
        "metrics_file": MODELS_DIR / "metrics.json",
        "models": {
            "Logistic Regression": ("logreg", MODELS_DIR / "logreg_pipeline.joblib"),
            "Linear SVM": ("linear_svm", MODELS_DIR / "linear_svm_pipeline.joblib"),
        },
        "placeholder": "Paste a global news headline or article here...",
        "samples": [
            "BREAKING: Secret alien base discovered under the White House lawn",
            "Reuters: Federal Reserve leaves benchmark interest rates unchanged",
        ],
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


# Hero Banner
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">NLP • Machine Learning • Explainable AI (LIME)</div>
        <h1 class="hero-title">🛡️ Fake News Detection System</h1>
        <p class="hero-subtitle">Analyze Nigerian and Global news headlines in real time with interpretable word-level explanations.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
st.sidebar.markdown("## ⚙️ Configuration")
selected_track_name = st.sidebar.selectbox("Select Dataset Track", list(TRACKS.keys()))
track_cfg = TRACKS[selected_track_name]

selected_model_name = st.sidebar.selectbox("Select Classifier", list(track_cfg["models"].keys()))
metric_key, model_path = track_cfg["models"][selected_model_name]

metrics_data = load_metrics(str(track_cfg["metrics_file"]))
if metrics_data and metric_key in metrics_data.get("models", {}):
    m = metrics_data["models"][metric_key]
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Performance (Test Set)")
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%")
    col2.metric("F1 Score", f"{m['f1']:.3f}")
    col3, col4 = st.sidebar.columns(2)
    col3.metric("Precision", f"{m['precision']:.3f}")
    col4.metric("Recall", f"{m['recall']:.3f}")
    st.sidebar.caption(f"Training rows (deduplicated): **{metrics_data.get('dataset_rows_after_dedup', 'N/A')}**")
else:
    st.sidebar.warning("Metrics file not found.")

st.sidebar.markdown("---")
st.sidebar.caption("Built with Scikit-learn, TF-IDF, LIME & Streamlit.")

# Session state for sample buttons
if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""

st.markdown("### 📝 Analyze a Headline or Article")
user_text = st.text_area(
    "Enter a news headline or article to analyze:",
    key="news_input",
    height=140,
    placeholder=track_cfg["placeholder"],
    label_visibility="collapsed",
)

# Quick sample buttons
s_col1, s_col2, s_col3 = st.columns([2, 2, 1])
if s_col1.button("Try Sample 1", use_container_width=True):
    st.session_state["news_input"] = track_cfg["samples"][0]
    st.rerun()
if s_col2.button("Try Sample 2", use_container_width=True):
    st.session_state["news_input"] = track_cfg["samples"][1]
    st.rerun()
if s_col3.button("Clear", use_container_width=True):
    st.session_state["news_input"] = ""
    st.rerun()

analyze_clicked = st.button("🔍 Analyze News", type="primary", use_container_width=True)

if analyze_clicked:
    if not user_text.strip():
        st.warning("Please paste a headline or click one of the sample buttons first.")
    elif not model_path.exists():
        st.error(f"Model file not found: `{model_path}`.")
    else:
        pipeline = load_pipeline(str(model_path))
        cleaned = clean_text(user_text)

        probs = pipeline.predict_proba([cleaned])[0]
        pred_idx = int(probs.argmax())
        pred_label = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx]) * 100
        fake_pct = float(probs[0]) * 100
        real_pct = float(probs[1]) * 100

        st.markdown("---")
        tab_summary, tab_lime = st.tabs(["📌 Prediction Summary", "🧠 LIME Explanation"])

        with tab_summary:
            card_class = "result-real" if pred_label == "Real" else "result-fake"
            icon = "✅" if pred_label == "Real" else "🚨"
            color = "#34d399" if pred_label == "Real" else "#f87171"

            st.markdown(
                f"""
                <div class="result-card {card_class}">
                    <div class="result-label">Model Verdict • {selected_model_name}</div>
                    <p class="result-verdict" style="color: {color};">{icon} {pred_label} News ({confidence:.1f}% Confidence)</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            p1, p2 = st.columns(2)
            with p1:
                st.write(f"**Fake Probability:** `{fake_pct:.1f}%`")
                st.progress(probs[0])
            with p2:
                st.write(f"**Real Probability:** `{real_pct:.1f}%`")
                st.progress(probs[1])

            st.info(
                "**Note:** Predictions are based on statistical word patterns (TF-IDF) from the selected training dataset. "
                "They do not verify real-world facts against live news sources."
            )

        with tab_lime:
            with st.spinner("Generating LIME word-level explanation..."):
                explainer = LimeTextExplainer(class_names=CLASS_NAMES)
                exp = explainer.explain_instance(
                    cleaned,
                    pipeline.predict_proba,
                    num_features=10,
                    num_samples=500,
                )
                html = exp.as_html()
                html = (
                    "<div style='background-color: #ffffff; padding: 14px; "
                    f"border-radius: 10px;'>{html}</div>"
                )
                st.iframe(html, height=430)