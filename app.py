import html as html_lib
import json
import re
from pathlib import Path

import joblib
import streamlit as st
from lime.lime_text import LimeTextExplainer

from utils import clean_text

st.set_page_config(
    page_title="Fake News Detector | NLP + LIME",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Force consistent dark navy/slate theme (prevents Streamlit Light Mode clashes)
st.markdown(
    """
<style>
    :root {
        color-scheme: dark;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #0F172A !important;
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #0B1120 !important;
        border-right: 1px solid #334155;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 860px;
    }
    /* Header */
    .app-header {
        border-bottom: 1px solid #334155;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
    }
    .app-kicker {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #94A3B8;
        margin-bottom: 0.3rem;
    }
    .app-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .app-subtitle {
        font-size: 0.92rem;
        color: #94A3B8;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    /* Labels for selectboxes & text area */
    label[data-testid="stWidgetLabel"] p {
        color: #94A3B8 !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
    }
    /* Dropdowns */
    div[data-baseweb="select"] > div {
        background-color: #1E293B !important;
        border: 1px solid #475569 !important;
        border-radius: 8px !important;
        color: #F8FAFC !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #F8FAFC !important;
    }
    div[data-baseweb="select"] svg {
        fill: #60A5FA !important;
        color: #60A5FA !important;
    }
    /* Dropdown menu list */
    ul[role="listbox"] {
        background-color: #1E293B !important;
        border: 1px solid #475569 !important;
    }
    ul[role="listbox"] li {
        color: #F8FAFC !important;
    }
    ul[role="listbox"] li:hover {
        background-color: #334155 !important;
    }
    /* Metrics Strip with tinted numbers */
    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin: 1rem 0 1.4rem 0;
    }
    .metric-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.8rem 0.95rem;
    }
    .metric-label {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
    }
    .metric-value {
        font-size: 1.3rem;
        font-weight: 700;
        margin-top: 2px;
        font-variant-numeric: tabular-nums;
    }
    .m-acc { color: #60A5FA; }
    .m-f1  { color: #A78BFA; }
    .m-pre { color: #34D399; }
    .m-rec { color: #FBBF24; }
    /* Text Area (recessed dark input with soft border + blue focus ring) */
    .stTextArea textarea {
        background-color: #0B1120 !important;
        border: 1px solid #475569 !important;
        border-radius: 8px !important;
        color: #F8FAFC !important;
        font-size: 0.96rem !important;
        padding: 12px 14px !important;
        caret-color: #3B82F6 !important;
    }
    .stTextArea textarea::placeholder {
        color: #64748B !important;
    }
    .stTextArea textarea:focus {
        border-color: #3B82F6 !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.35) !important;
        outline: none !important;
    }
    /* Sample Buttons (neutral slate) */
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.88rem;
        border: 1px solid #475569;
        background-color: #334155;
        color: #F8FAFC;
        transition: all 0.15s ease;
    }
    div.stButton > button:hover {
        background-color: #475569;
        border-color: #64748B;
        color: #F8FAFC;
    }
    /* Clear Button (subtle red outline) */
    div[data-testid="stHorizontalBlock"] > div:last-child div.stButton > button {
        background-color: transparent !important;
        border: 1px solid #EF4444 !important;
        color: #F87171 !important;
    }
    div[data-testid="stHorizontalBlock"] > div:last-child div.stButton > button:hover {
        background-color: rgba(239, 68, 68, 0.15) !important;
        border-color: #F87171 !important;
        color: #FCA5A5 !important;
    }
    /* Primary Analyze Button (Bright Blue) */
    div.stButton > button[kind="primary"] {
        background-color: #3B82F6 !important;
        color: #F8FAFC !important;
        border: 1px solid #3B82F6 !important;
        font-weight: 700 !important;
        margin-top: 0.35rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
    }
    /* Verdict Box */
    .verdict-box {
        border-radius: 8px;
        padding: 1.15rem 1.35rem;
        margin: 0.85rem 0 1.1rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .verdict-real {
        background-color: #052E16;
        border: 1px solid #10B981;
        border-left: 5px solid #22C55E;
    }
    .verdict-fake {
        background-color: #450A0A;
        border: 1px solid #EF4444;
        border-left: 5px solid #EF4444;
    }
    .verdict-meta {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #CBD5E1;
    }
    .verdict-label {
        font-size: 1.45rem;
        font-weight: 700;
        margin-top: 2px;
    }
    .verdict-conf {
        text-align: right;
        font-variant-numeric: tabular-nums;
    }
    /* Highlighted Text */
    .hl-box {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        line-height: 1.85;
        font-size: 0.96rem;
        color: #F8FAFC;
        margin-bottom: 1rem;
        word-wrap: break-word;
    }
    /* LIME Bars */
    .lime-list {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }
    .lime-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 9px;
        font-size: 0.85rem;
    }
    .lime-row:last-child {
        margin-bottom: 0;
    }
    .lime-word {
        width: 112px;
        flex-shrink: 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        color: #F8FAFC;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .lime-bar-wrap {
        flex: 1;
        min-width: 40px;
        background: #0F172A;
        border-radius: 4px;
        height: 9px;
        overflow: hidden;
    }
    .lime-bar {
        height: 100%;
        border-radius: 4px;
    }
    .lime-val {
        width: 84px;
        flex-shrink: 0;
        text-align: right;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.78rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }
    .section-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #F8FAFC;
        margin: 1.1rem 0 0.5rem 0;
    }
    /* Mobile Responsive */
    @media (max-width: 640px) {
        .block-container {
            padding-top: 1.2rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        .app-title {
            font-size: 1.42rem;
        }
        .metrics-grid {
            grid-template-columns: repeat(2, 1fr);
            gap: 8px;
        }
        .metric-value {
            font-size: 1.12rem;
        }
        .verdict-box {
            flex-direction: column;
            align-items: flex-start;
            gap: 0.4rem;
        }
        .verdict-conf {
            text-align: left;
        }
        .lime-word {
            width: 82px;
            font-size: 0.78rem;
        }
        .lime-val {
            width: 72px;
            font-size: 0.72rem;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)

MODELS_DIR = Path("models")
CLASS_NAMES = ["Fake", "Real"]

TRACKS = {
    "Nigerian News": {
        "metrics_file": MODELS_DIR / "ng_metrics.json",
        "models": {
            "Logistic Regression": ("ng_logreg", MODELS_DIR / "ng_logreg_pipeline.joblib"),
            "Linear SVM": ("ng_linear_svm", MODELS_DIR / "ng_linear_svm_pipeline.joblib"),
        },
        "placeholder": "Paste a Nigerian news headline or short article...",
        "samples": [
            "Government introduces N5,000 fine for speaking pidgin in public",
            "INEC releases official timetable for the 2027 general elections",
        ],
    },
    "Global News (ISOT)": {
        "metrics_file": MODELS_DIR / "metrics.json",
        "models": {
            "Logistic Regression": ("logreg", MODELS_DIR / "logreg_pipeline.joblib"),
            "Linear SVM": ("linear_svm", MODELS_DIR / "linear_svm_pipeline.joblib"),
        },
        "placeholder": "Paste a global news headline or short article...",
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
            if w > 0:
                bg = "rgba(16, 185, 129, 0.22)"
                bd = "#10B981"
            else:
                bg = "rgba(239, 68, 68, 0.24)"
                bd = "#EF4444"
            out.append(
                f"<span style='background:{bg}; border-bottom:2px solid {bd}; "
                f"padding:1px 4px; border-radius:3px;'>{safe_tok}</span>"
            )
        else:
            out.append(safe_tok)
    return "".join(out)


if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""

# Header
st.markdown(
    """
<div class="app-header">
    <div class="app-kicker">NLP Classification &bull; LIME Interpretability</div>
    <h1 class="app-title">Fake News Detection System</h1>
    <p class="app-subtitle">Compare Logistic Regression and Linear SVM predictions on Nigerian and Global news datasets.</p>
</div>
""",
    unsafe_allow_html=True,
)

# Inline controls
c_track, c_model = st.columns(2)
with c_track:
    selected_track_name = st.selectbox("Dataset Track", list(TRACKS.keys()))
track_cfg = TRACKS[selected_track_name]
with c_model:
    selected_model_name = st.selectbox("Model", list(track_cfg["models"].keys()))
metric_key, model_path = track_cfg["models"][selected_model_name]

metrics_data = load_metrics(str(track_cfg["metrics_file"]))
m = metrics_data.get("models", {}).get(metric_key) if metrics_data else None

# Tinted 4-column desktop / 2x2 mobile metrics strip
if m:
    st.markdown(
        f"""
<div class="metrics-grid">
    <div class="metric-card">
        <div class="metric-label">Accuracy</div>
        <div class="metric-value m-acc">{m['accuracy'] * 100:.1f}%</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">F1 Score</div>
        <div class="metric-value m-f1">{m['f1']:.3f}</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Precision</div>
        <div class="metric-value m-pre">{m['precision']:.3f}</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Recall</div>
        <div class="metric-value m-rec">{m['recall']:.3f}</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

# Input
user_text = st.text_area(
    "Headline or article",
    key="news_input",
    height=125,
    placeholder=track_cfg["placeholder"],
    label_visibility="collapsed",
)

b1, b2, b3 = st.columns([2, 2, 1])
b1.button("Sample 1", use_container_width=True, on_click=set_sample_text, args=(track_cfg["samples"][0],))
b2.button("Sample 2", use_container_width=True, on_click=set_sample_text, args=(track_cfg["samples"][1],))
b3.button("Clear", use_container_width=True, on_click=set_sample_text, args=("",))

analyze = st.button("Analyze Text", type="primary", use_container_width=True)

if analyze:
    if not user_text.strip():
        st.warning("Enter a headline or select a sample first.")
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
        v_color = "#22C55E" if pred_label == "Real" else "#F87171"

        st.markdown(
            f"""
<div class="verdict-box {v_cls}">
    <div>
        <div class="verdict-meta">{selected_track_name} &bull; {selected_model_name}</div>
        <div class="verdict-label" style="color:{v_color};">{pred_label} News</div>
    </div>
    <div class="verdict-conf">
        <div class="verdict-meta">Confidence</div>
        <div class="verdict-label" style="color:#F8FAFC;">{conf:.1f}%</div>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

        p1, p2 = st.columns(2)
        with p1:
            st.caption(f"Fake: **{fake_pct:.1f}%**")
            st.progress(probs[0])
        with p2:
            st.caption(f"Real: **{real_pct:.1f}%**")
            st.progress(probs[1])

        with st.spinner("Calculating LIME word weights..."):
            explainer = get_explainer()
            exp = explainer.explain_instance(
                cleaned,
                pipeline.predict_proba,
                num_features=8,
                num_samples=150,
            )
            word_weights = exp.as_list()
            weights_dict = {w.lower(): val for w, val in word_weights}

        st.markdown("<div class='section-title'>Highlighted Text</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='hl-box'>{render_highlighted_text(user_text, weights_dict)}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='section-title'>Word Influence (LIME)</div>", unsafe_allow_html=True)
        max_w = max((abs(v) for _, v in word_weights), default=1.0) or 1.0
        rows_html = []
        for word, weight in sorted(word_weights, key=lambda x: abs(x[1]), reverse=True):
            pct = min(100, int((abs(weight) / max_w) * 100))
            if weight > 0:
                color = "#10B981"
                tag = "REAL"
            else:
                color = "#EF4444"
                tag = "FAKE"
            rows_html.append(
                f"<div class='lime-row'>"
                f"<div class='lime-word'>{html_lib.escape(word)}</div>"
                f"<div class='lime-bar-wrap'><div class='lime-bar' style='width:{pct}%; background:{color};'></div></div>"
                f"<div class='lime-val' style='color:{color};'>{tag} {abs(weight):.3f}</div>"
                f"</div>"
            )
        st.markdown(f"<div class='lime-list'>{''.join(rows_html)}</div>", unsafe_allow_html=True)
        st.caption("Green pushes toward Real; red pushes toward Fake. Based on TF-IDF word patterns, not live fact-checking.")

# Minimal sidebar info
st.sidebar.markdown("**About**")
st.sidebar.caption("Dual-track fake news classifier using TF-IDF, Scikit-learn, and LIME explanations.")
if metrics_data:
    st.sidebar.caption(f"Deduplicated rows ({selected_track_name}): **{metrics_data.get('dataset_rows_after_dedup', 'N/A')}**")