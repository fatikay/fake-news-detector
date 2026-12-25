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

# Clean, modern styling with proper top padding for Streamlit Cloud
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 3rem;
            max-width: 1080px;
        }
        /* Hero Banner */
        .hero-card {
            background: linear-gradient(125deg, #0b1120 0%, #172554 60%, #1e3a8a 100%);
            padding: 2rem 2.2rem;
            border-radius: 18px;
            border: 1px solid rgba(96, 165, 250, 0.25);
            margin-bottom: 1.8rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
        }
        .hero-pill {
            display: inline-block;
            background: rgba(56, 189, 248, 0.14);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.6px;
            text-transform: uppercase;
            margin-bottom: 0.75rem;
        }
        .hero-title {
            color: #f8fafc;
            font-size: 2.15rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            color: #cbd5e1;
            font-size: 0.98rem;
            margin: 0;
            line-height: 1.5;
        }
        /* Verdict Cards */
        .verdict-card {
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            margin: 0.5rem 0 1.2rem 0;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .verdict-real {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(5, 150, 105, 0.06));
            border-left: 6px solid #10b981;
        }
        .verdict-fake {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(185, 28, 28, 0.06));
            border-left: 6px solid #ef4444;
        }
        .verdict-meta {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #cbd5e1;
            margin-bottom: 0.3rem;
            font-weight: 600;
        }
        .verdict-title {
            font-size: 1.85rem;
            font-weight: 800;
            margin: 0;
        }
        /* Sidebar Metric Cards */
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.045);
            border: 1px solid rgba(255, 255, 255, 0.09);
            padding: 10px 14px;
            border-radius: 12px;
        }
        /* Input box */
        .stTextArea textarea {
            border-radius: 12px !important;
            border: 1px solid rgba(148, 163, 184, 0.25) !important;
            padding: 14px !important;
            font-size: 0.98rem !important;
            background-color: #0f172a !important;
        }
        /* Buttons */
        div.stButton > button {
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.15s ease;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #2563eb 0%, #3b82f6 100%);
            border: none;
            color: white;
            font-weight: 700;
            padding: 0.65rem 1.2rem;
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.3);
        }
        div.stButton > button[kind="primary"]:hover {
            box-shadow: 0 8px 22px rgba(37, 99, 235, 0.45);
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


# Callback helper fixes StreamlitWidgetAlreadyInstantiatedError
def set_sample_text(text: str):
    st.session_state["news_input"] = text


if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""

# Sidebar Controls
st.sidebar.markdown("## ⚙️ Configuration")
selected_track_name = st.sidebar.selectbox("Dataset Track", list(TRACKS.keys()))
track_cfg = TRACKS[selected_track_name]

selected_model_name = st.sidebar.selectbox("Classifier", list(track_cfg["models"].keys()))
metric_key, model_path = track_cfg["models"][selected_model_name]

metrics_data = load_metrics(str(track_cfg["metrics_file"]))
if metrics_data and metric_key in metrics_data.get("models", {}):
    m = metrics_data["models"][metric_key]
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Test Set Metrics")
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%")
    col2.metric("F1 Score", f"{m['f1']:.3f}")
    col3, col4 = st.sidebar.columns(2)
    col3.metric("Precision", f"{m['precision']:.3f}")
    col4.metric("Recall", f"{m['recall']:.3f}")
    st.sidebar.caption(f"Deduplicated rows: **{metrics_data.get('dataset_rows_after_dedup', 'N/A')}**")
else:
    st.sidebar.warning("Metrics file not found.")

st.sidebar.markdown("---")
st.sidebar.caption("Scikit-learn • TF-IDF • LIME • Streamlit")

# Hero Header
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-pill">NLP • Machine Learning • Explainable AI</div>
        <h1 class="hero-title">🛡️ Fake News Detection System</h1>
        <p class="hero-subtitle">Real-time classification for Nigerian and Global news headlines with word-level LIME interpretability.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Input Section
st.markdown("#### 📝 Enter a News Headline or Article")
user_text = st.text_area(
    "News text",
    key="news_input",
    height=135,
    placeholder=track_cfg["placeholder"],
    label_visibility="collapsed",
)

# Sample buttons using safe on_click callbacks
b1, b2, b3 = st.columns([2, 2, 1])
b1.button(
    "Try Sample 1",
    use_container_width=True,
    on_click=set_sample_text,
    args=(track_cfg["samples"][0],),
)
b2.button(
    "Try Sample 2",
    use_container_width=True,
    on_click=set_sample_text,
    args=(track_cfg["samples"][1],),
)
b3.button(
    "Clear",
    use_container_width=True,
    on_click=set_sample_text,
    args=("",),
)

st.write("")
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
            card_cls = "verdict-real" if pred_label == "Real" else "verdict-fake"
            icon = "✅" if pred_label == "Real" else "🚨"
            color = "#34d399" if pred_label == "Real" else "#f87171"

            st.markdown(
                f"""
                <div class="verdict-card {card_cls}">
                    <div class="verdict-meta">{selected_track_name} • {selected_model_name}</div>
                    <p class="verdict-title" style="color: {color};">{icon} {pred_label} News — {confidence:.1f}% Confidence</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            p1, p2 = st.columns(2)
            with p1:
                st.write(f"**Fake News Probability:** `{fake_pct:.1f}%`")
                st.progress(probs[0])
            with p2:
                st.write(f"**Real News Probability:** `{real_pct:.1f}%`")
                st.progress(probs[1])

            st.info(
                "**Note:** Predictions rely on statistical word patterns (TF-IDF) learned from the training dataset. "
                "They do not verify facts against live news sources."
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
                    f"border-radius: 12px;'>{html}</div>"
                )
                st.iframe(html, height=430)