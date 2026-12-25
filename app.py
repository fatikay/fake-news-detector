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

# Clean, restrained editorial theme with mobile-first responsive CSS
st.markdown(
    """
    <style>
        .stApp {
            background-color: #111318;
            color: #e5e7eb;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 860px;
        }
        section[data-testid="stSidebar"] {
            background-color: #0d0f13;
            border-right: 1px solid #232730;
        }
        /* Header */
        .app-header {
            border-bottom: 1px solid #262b36;
            padding-bottom: 1rem;
            margin-bottom: 1.25rem;
        }
        .app-kicker {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #9ca3af;
            margin-bottom: 0.3rem;
        }
        .app-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #f9fafb;
            margin: 0;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }
        .app-subtitle {
            font-size: 0.92rem;
            color: #9ca3af;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        /* Metrics Strip */
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 10px;
            margin-bottom: 1.4rem;
        }
        .metric-card {
            background: #171a21;
            border: 1px solid #262b36;
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
        }
        .metric-label {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #8b949e;
        }
        .metric-value {
            font-size: 1.25rem;
            font-weight: 600;
            color: #f3f4f6;
            margin-top: 2px;
            font-variant-numeric: tabular-nums;
        }
        /* Input Box */
        .stTextArea textarea {
            background-color: #171a21 !important;
            border: 1px solid #2d333f !important;
            border-radius: 6px !important;
            color: #f3f4f6 !important;
            font-size: 0.96rem !important;
            padding: 12px !important;
        }
        .stTextArea textarea:focus {
            border-color: #6b7280 !important;
        }
        /* Buttons */
        div.stButton > button {
            border-radius: 6px;
            font-weight: 500;
            font-size: 0.88rem;
            border: 1px solid #2d333f;
            background-color: #171a21;
            color: #e5e7eb;
        }
        div.stButton > button[kind="primary"] {
            background-color: #f3f4f6;
            color: #111318;
            border: 1px solid #f3f4f6;
            font-weight: 600;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #d1d5db;
            border-color: #d1d5db;
            color: #111318;
        }
        /* Verdict Box */
        .verdict-box {
            background: #171a21;
            border: 1px solid #262b36;
            border-radius: 6px;
            padding: 1.1rem 1.25rem;
            margin: 0.75rem 0 1.1rem 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
        }
        .verdict-real {
            border-left: 4px solid #2ea043;
        }
        .verdict-fake {
            border-left: 4px solid #da3633;
        }
        .verdict-meta {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #8b949e;
        }
        .verdict-label {
            font-size: 1.4rem;
            font-weight: 700;
            margin-top: 2px;
        }
        .verdict-conf {
            text-align: right;
            font-variant-numeric: tabular-nums;
        }
        /* Highlighted Text */
        .hl-box {
            background: #171a21;
            border: 1px solid #262b36;
            border-radius: 6px;
            padding: 0.9rem 1.05rem;
            line-height: 1.85;
            font-size: 0.96rem;
            color: #e5e7eb;
            margin-bottom: 1rem;
            word-wrap: break-word;
        }
        /* LIME Bars */
        .lime-list {
            background: #171a21;
            border: 1px solid #262b36;
            border-radius: 6px;
            padding: 0.85rem 1rem;
        }
        .lime-row {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 8px;
            font-size: 0.85rem;
        }
        .lime-row:last-child {
            margin-bottom: 0;
        }
        .lime-word {
            width: 110px;
            flex-shrink: 0;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            color: #e5e7eb;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .lime-bar-wrap {
            flex: 1;
            min-width: 40px;
            background: #232730;
            border-radius: 4px;
            height: 8px;
            overflow: hidden;
        }
        .lime-bar {
            height: 100%;
            border-radius: 4px;
        }
        .lime-val {
            width: 82px;
            flex-shrink: 0;
            text-align: right;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.78rem;
            font-variant-numeric: tabular-nums;
        }
        .section-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #f3f4f6;
            margin: 1rem 0 0.5rem 0;
        }
        /* Mobile Responsive Adjustments */
        @media (max-width: 640px) {
            .block-container {
                padding-top: 1.2rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .app-title {
                font-size: 1.4rem;
            }
            .metrics-grid {
                grid-template-columns: repeat(2, 1fr);
                gap: 8px;
            }
            .metric-value {
                font-size: 1.1rem;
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
                bg = "rgba(46, 160, 67, 0.22)"
                bd = "#2ea043"
            else:
                bg = "rgba(218, 54, 51, 0.22)"
                bd = "#da3633"
            out.append(
                f"<span style='background:{bg}; border-bottom:2px solid {bd}; "
                f"padding:1px 4px; border-radius:3px;'>{safe_tok}</span>"
            )
        else:
            out.append(safe_tok)
    return "".join(out)


if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""

# Clean Header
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

# Inline controls (better for mobile than hiding everything in the sidebar)
c_track, c_model = st.columns(2)
with c_track:
    selected_track_name = st.selectbox("Dataset Track", list(TRACKS.keys()))
track_cfg = TRACKS[selected_track_name]
with c_model:
    selected_model_name = st.selectbox("Model", list(track_cfg["models"].keys()))
metric_key, model_path = track_cfg["models"][selected_model_name]

metrics_data = load_metrics(str(track_cfg["metrics_file"]))
m = metrics_data.get("models", {}).get(metric_key) if metrics_data else None

# Compact 4-column desktop / 2x2 mobile metrics strip
if m:
    st.markdown(
        f"""
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Accuracy</div>
                <div class="metric-value">{m['accuracy'] * 100:.1f}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">F1 Score</div>
                <div class="metric-value">{m['f1']:.3f}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Precision</div>
                <div class="metric-value">{m['precision']:.3f}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Recall</div>
                <div class="metric-value">{m['recall']:.3f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Input
user_text = st.text_area(
    "Headline or article",
    key="news_input",
    height=120,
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
        v_color = "#3fb950" if pred_label == "Real" else "#f85149"

        st.markdown(
            f"""
            <div class="verdict-box {v_cls}">
                <div>
                    <div class="verdict-meta">{selected_track_name} &bull; {selected_model_name}</div>
                    <div class="verdict-label" style="color:{v_color};">{pred_label} News</div>
                </div>
                <div class="verdict-conf">
                    <div class="verdict-meta">Confidence</div>
                    <div class="verdict-label" style="color:#f3f4f6;">{conf:.1f}%</div>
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
                color = "#2ea043"
                tag = "REAL"
            else:
                color = "#da3633"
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
        st.markdown(f"<div class='lime-list'>{''.join(rows_html)}</div>", unsafe_allow_html=True)
        st.caption("Green pushes toward Real; red pushes toward Fake. Based on TF-IDF word patterns, not live fact-checking.")

# Minimal sidebar info
st.sidebar.markdown("**About**")
st.sidebar.caption("Dual-track fake news classifier using TF-IDF, Scikit-learn, and LIME explanations.")
if metrics_data:
    st.sidebar.caption(f"Deduplicated rows ({selected_track_name}): **{metrics_data.get('dataset_rows_after_dedup', 'N/A')}**")