import html as html_lib
import json
import re
from pathlib import Path

import joblib
import streamlit as st
from lime.lime_text import LimeTextExplainer

from utils import clean_text

st.set_page_config(
    page_title="VeriNews AI • Fake News Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Editorial / Cyber-Verification Theme
st.markdown(
    """
    <style>
        /* Subtle dark grid background */
        .stApp {
            background-color: #070b14;
            background-image: radial-gradient(rgba(148, 163, 184, 0.12) 1px, transparent 1px);
            background-size: 22px 22px;
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 1080px;
        }
        /* Sidebar polish */
        section[data-testid="stSidebar"] {
            background-color: #0b1120;
            border-right: 1px solid rgba(148, 163, 184, 0.12);
        }
        /* Brand Top Bar */
        .brand-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.7rem 1.2rem;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 12px;
            margin-bottom: 1.4rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.78rem;
            color: #94a3b8;
        }
        .brand-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            background: #10b981;
            border-radius: 50%;
            margin-right: 8px;
            box-shadow: 0 0 8px #10b981;
        }
        /* Hero Header */
        .hero-box {
            padding: 1.8rem 2rem;
            border-radius: 16px;
            background: linear-gradient(135deg, #0f172a 0%, #111827 50%, #06282e 100%);
            border: 1px solid rgba(16, 185, 129, 0.25);
            margin-bottom: 1.4rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4);
        }
        .hero-title {
            font-size: 2.3rem;
            font-weight: 800;
            margin: 0;
            background: linear-gradient(90deg, #f8fafc 0%, #6ee7b7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -0.02em;
        }
        .hero-sub {
            color: #cbd5e1;
            font-size: 0.98rem;
            margin-top: 0.45rem;
            margin-bottom: 0;
        }
        /* KPI Strip */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 12px;
            margin-bottom: 1.5rem;
        }
        .kpi-card {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        .kpi-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
        }
        .kpi-val {
            font-size: 1.35rem;
            font-weight: 800;
            color: #f1f5f9;
            margin-top: 2px;
        }
        /* Verdict Card */
        .verdict-box {
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            margin: 0.8rem 0 1.2rem 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .verdict-fake {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.18), rgba(127, 29, 29, 0.25));
            border: 1px solid rgba(239, 68, 68, 0.45);
            border-left: 6px solid #ef4444;
        }
        .verdict-real {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.25));
            border: 1px solid rgba(16, 185, 129, 0.45);
            border-left: 6px solid #10b981;
        }
        .verdict-tag {
            font-size: 0.75rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #cbd5e1;
            font-weight: 600;
        }
        .verdict-main {
            font-size: 1.9rem;
            font-weight: 800;
            margin: 2px 0 0 0;
        }
        .verdict-score {
            text-align: right;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }
        /* Highlighted Text Box */
        .hl-box {
            background: #0f172a;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            line-height: 1.9;
            font-size: 1.02rem;
            color: #e2e8f0;
            margin-bottom: 1rem;
        }
        /* Custom LIME Bars */
        .lime-row {
            display: flex;
            align-items: center;
            margin-bottom: 8px;
            font-size: 0.9rem;
        }
        .lime-word {
            width: 130px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            color: #e2e8f0;
            font-weight: 600;
        }
        .lime-bar-wrap {
            flex: 1;
            background: rgba(255, 255, 255, 0.06);
            border-radius: 6px;
            height: 12px;
            overflow: hidden;
            margin: 0 12px;
        }
        .lime-bar {
            height: 100%;
            border-radius: 6px;
        }
        .lime-val {
            width: 75px;
            text-align: right;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.82rem;
        }
        /* Input & Primary Button */
        .stTextArea textarea {
            background-color: #0f172a !important;
            border: 1px solid rgba(148, 163, 184, 0.25) !important;
            border-radius: 12px !important;
            color: #f8fafc !important;
            font-size: 1rem !important;
            padding: 14px !important;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #059669 0%, #10b981 100%);
            border: none;
            color: #022c22;
            font-weight: 800;
            border-radius: 10px;
            padding: 0.65rem 1.4rem;
            box-shadow: 0 6px 20px rgba(16, 185, 129, 0.28);
        }
        div.stButton > button {
            border-radius: 10px;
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
        "placeholder": "Paste a Nigerian news headline or article snippet...",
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
        "placeholder": "Paste a global news headline or article snippet...",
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


@st.cache_resource
def get_explainer():
    return LimeTextExplainer(class_names=CLASS_NAMES)


def set_sample_text(text: str):
    st.session_state["news_input"] = text


def render_highlighted_text(raw_text: str, weights_dict: dict) -> str:
    tokens = re.split(r"(\W+)", raw_text)
    out = []
    for tok in tokens:
        safe_tok = html_lib.escape(tok)
        key = tok.lower()
        if key in weights_dict:
            w = weights_dict[key]
            # LIME weights: positive -> Real (index 1), negative -> Fake (index 0)
            if w > 0:
                bg = "rgba(16, 185, 129, 0.28)"
                bd = "#10b981"
            else:
                bg = "rgba(239, 68, 68, 0.28)"
                bd = "#ef4444"
            out.append(
                f"<span style='background:{bg}; border-bottom:2px solid {bd}; "
                f"padding:1px 5px; border-radius:4px; font-weight:600;'>{safe_tok}</span>"
            )
        else:
            out.append(safe_tok)
    return "".join(out)


if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""

# Sidebar
st.sidebar.markdown("## 🎛️ Control Panel")
selected_track_name = st.sidebar.selectbox("Dataset Track", list(TRACKS.keys()))
track_cfg = TRACKS[selected_track_name]

selected_model_name = st.sidebar.selectbox("Classifier", list(track_cfg["models"].keys()))
metric_key, model_path = track_cfg["models"][selected_model_name]

metrics_data = load_metrics(str(track_cfg["metrics_file"]))
m = metrics_data.get("models", {}).get(metric_key) if metrics_data else None

st.sidebar.markdown("---")
st.sidebar.markdown("**Engine:** TF-IDF + Scikit-learn")
st.sidebar.markdown("**Explainability:** Fast LIME (native UI)")
if metrics_data:
    st.sidebar.caption(f"Deduplicated rows: **{metrics_data.get('dataset_rows_after_dedup', 'N/A')}**")

# Top Status Bar
st.markdown(
    f"""
    <div class="brand-bar">
        <span><span class="brand-dot"></span>VERINEWS AI • ONLINE</span>
        <span>{selected_track_name.upper()} | {selected_model_name.upper()}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Hero Banner
st.markdown(
    """
    <div class="hero-box">
        <h1 class="hero-title">Fake News Detection Engine</h1>
        <p class="hero-sub">Dual-track NLP verification with lightweight, instant LIME word-level attribution.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI Strip
if m:
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Accuracy</div>
                <div class="kpi-val">{m['accuracy'] * 100:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">F1 Score</div>
                <div class="kpi-val">{m['f1']:.3f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Precision</div>
                <div class="kpi-val">{m['precision']:.3f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Recall</div>
                <div class="kpi-val">{m['recall']:.3f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Input Area
user_text = st.text_area(
    "Headline or article",
    key="news_input",
    height=125,
    placeholder=track_cfg["placeholder"],
    label_visibility="collapsed",
)

b1, b2, b3 = st.columns([2, 2, 1])
b1.button("Sample 1 (Check)", use_container_width=True, on_click=set_sample_text, args=(track_cfg["samples"][0],))
b2.button("Sample 2 (Check)", use_container_width=True, on_click=set_sample_text, args=(track_cfg["samples"][1],))
b3.button("Clear", use_container_width=True, on_click=set_sample_text, args=("",))

st.write("")
if st.button("Analyze Headline", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("Paste a headline or click a sample button first.")
    elif not model_path.exists():
        st.error(f"Model file not found: `{model_path}`.")
    else:
        pipeline = load_pipeline(str(model_path))
        cleaned = clean_text(user_text)

        probs = pipeline.predict_proba([cleaned])[0]
        pred_idx = int(probs.argmax())
        pred_label = CLASS_NAMES[pred_idx]
        conf = float(probs[pred_idx]) * 100
        fake_pct = float(probs[0]) * 100
        real_pct = float(probs[1]) * 100

        v_cls = "verdict-real" if pred_label == "Real" else "verdict-fake"
        v_color = "#34d399" if pred_label == "Real" else "#f87171"
        v_icon = "VERIFIED REAL" if pred_label == "Real" else "FLAGGED FAKE"

        st.markdown(
            f"""
            <div class="verdict-box {v_cls}">
                <div>
                    <div class="verdict-tag">{selected_model_name} • Prediction</div>
                    <div class="verdict-main" style="color:{v_color};">{v_icon}</div>
                </div>
                <div class="verdict-score">
                    <div class="verdict-tag">Confidence</div>
                    <div class="verdict-main" style="color:#f8fafc;">{conf:.1f}%</div>
                </div>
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

        # Fast, crash-free LIME explanation (no heavy JS iframe!)
        with st.spinner("Computing word-level attribution..."):
            explainer = get_explainer()
            exp = explainer.explain_instance(
                cleaned,
                pipeline.predict_proba,
                num_features=8,
                num_samples=150,
            )
            word_weights = exp.as_list()
            weights_dict = {w.lower(): val for w, val in word_weights}

        st.markdown("#### Key Words Behind This Verdict (LIME)")
        st.markdown(
            f"<div class='hl-box'>{render_highlighted_text(user_text, weights_dict)}</div>",
            unsafe_allow_html=True,
        )

        max_w = max((abs(v) for _, v in word_weights), default=1.0) or 1.0
        rows_html = []
        for word, weight in sorted(word_weights, key=lambda x: abs(x[1]), reverse=True):
            pct = min(100, int((abs(weight) / max_w) * 100))
            if weight > 0:
                color = "#10b981"
                tag = "REAL"
            else:
                color = "#ef4444"
                tag = "FAKE"
            rows_html.append(
                f"""
                <div class="lime-row">
                    <div class="lime-word">{html_lib.escape(word)}</div>
                    <div class="lime-bar-wrap">
                        <div class="lime-bar" style="width:{pct}%; background:{color};"></div>
                    </div>
                    <div class="lime-val" style="color:{color};">{tag} {abs(weight):.3f}</div>
                </div>
                """
            )
        st.markdown("".join(rows_html), unsafe_allow_html=True)
        st.caption("Green pushes toward **Real** • Red pushes toward **Fake**. Based on statistical word patterns (TF-IDF), not live fact-checking.")