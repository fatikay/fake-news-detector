import html as html_lib
import json
import random
import re
from pathlib import Path

import joblib
import streamlit as st
from lime.lime_text import LimeTextExplainer

from utils import clean_text

st.set_page_config(
    page_title="Fake News Detector | Editorial NLP",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""

# Pure CSS adaptive theme — automatically follows device / browser Dark & Light mode
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

    /* Default: Dark Mode (Mahogany & Brass) */
    :root {
        color-scheme: dark;
        --bg: #140D0A;
        --bg-glow: radial-gradient(circle at 18% 12%, rgba(212, 175, 55, 0.14), transparent 42%),
                   radial-gradient(circle at 85% 85%, rgba(153, 27, 27, 0.16), transparent 45%);
        --sidebar-bg: #0F0907;
        --card-bg: rgba(38, 24, 18, 0.72);
        --input-bg: rgba(18, 11, 8, 0.85);
        --border: rgba(212, 175, 55, 0.28);
        --input-border: rgba(212, 175, 55, 0.35);
        --text-primary: #FAF3E8;
        --text-secondary: #CBBBA0;
        --placeholder: #8C7B65;
        --gold: #D4AF37;
        --gold-soft: #E6C767;
        --btn-bg: rgba(48, 31, 22, 0.85);
        --btn-hover: rgba(68, 44, 31, 0.95);
        --btn-text: #FAF3E8;
        --primary-bg: linear-gradient(135deg, #D4AF37 0%, #B88E1E 100%);
        --primary-text: #1A110C;
        --real-bg: rgba(6, 78, 59, 0.55);
        --real-border: #10B981;
        --real-text: #6EE7B7;
        --fake-bg: rgba(127, 29, 29, 0.58);
        --fake-border: #DC2626;
        --fake-text: #FCA5A5;
        --unc-bg: rgba(120, 53, 15, 0.55);
        --unc-border: #D97706;
        --unc-text: #FCD34D;
        --bar-track: rgba(255, 255, 255, 0.08);
        --hl-real-bg: rgba(16, 185, 129, 0.24);
        --hl-fake-bg: rgba(220, 38, 38, 0.26);
        --card-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
    }

    /* Automatic Light Mode (Ivory & Burnished Gold) */
    @media (prefers-color-scheme: light) {
        :root {
            color-scheme: light;
            --bg: #F8F4EC;
            --bg-glow: radial-gradient(circle at 18% 12%, rgba(180, 134, 24, 0.10), transparent 42%),
                       radial-gradient(circle at 85% 85%, rgba(153, 27, 27, 0.06), transparent 45%);
            --sidebar-bg: #EFE9DC;
            --card-bg: rgba(255, 252, 245, 0.88);
            --input-bg: #FFFFFF;
            --border: rgba(161, 122, 34, 0.30);
            --input-border: rgba(161, 122, 34, 0.40);
            --text-primary: #1F1611;
            --text-secondary: #5E4E3E;
            --placeholder: #9A8B7A;
            --gold: #9F7A1C;
            --gold-soft: #B58D25;
            --btn-bg: #EFE7D6;
            --btn-hover: #E4D7BE;
            --btn-text: #1F1611;
            --primary-bg: linear-gradient(135deg, #B58D25 0%, #8C6A13 100%);
            --primary-text: #FFFFFF;
            --real-bg: rgba(236, 253, 245, 0.94);
            --real-border: #059669;
            --real-text: #065F46;
            --fake-bg: rgba(254, 242, 242, 0.94);
            --fake-border: #B91C1C;
            --fake-text: #991B1B;
            --unc-bg: rgba(255, 251, 235, 0.94);
            --unc-border: #B45309;
            --unc-text: #92400E;
            --bar-track: rgba(31, 22, 17, 0.10);
            --hl-real-bg: rgba(16, 185, 129, 0.20);
            --hl-fake-bg: rgba(185, 28, 28, 0.16);
            --card-shadow: 0 8px 24px rgba(31, 22, 17, 0.08);
        }
    }

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: var(--bg) !important;
        background-image: var(--bg-glow) !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: var(--sidebar-bg) !important;
        border-right: 1px solid var(--border);
    }
    .block-container {
        padding-top: 3.75rem !important;
        padding-bottom: 3rem !important;
        max-width: 880px;
    }
    /* Full-Width Glassmorphism Hero Card */
    .hero-card {
        background: var(--card-bg);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.75rem 2rem;
        margin-top: 0.5rem;
        margin-bottom: 1.4rem;
        box-shadow: var(--card-shadow);
    }
    .hero-kicker {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: var(--gold);
        margin-bottom: 0.45rem;
    }
    .hero-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
        line-height: 1.12;
        letter-spacing: 0.01em;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        color: var(--text-secondary);
        margin-top: 0.5rem;
        margin-bottom: 0;
    }
    /* Labels */
    label[data-testid="stWidgetLabel"] p {
        color: var(--text-secondary) !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    [data-testid="stCaptionContainer"] p,
    .stMarkdown p {
        color: var(--text-secondary);
    }

    /* Animated Editorial Dropdowns (Dataset Track & Model) */
    @keyframes menuSlideIn {
        from {
            opacity: 0;
            transform: translateY(-6px) scale(0.985);
        }
        to {
            opacity: 1;
            transform: translateY(0) scale(1);
        }
    }

    div[data-baseweb="select"] > div {
        position: relative;
        overflow: hidden;
        background-color: var(--card-bg) !important;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid var(--input-border) !important;
        border-radius: 12px !important;
        color: var(--text-primary) !important;
        transition:
            border-color 0.25s ease,
            box-shadow 0.25s ease,
            transform 0.2s cubic-bezier(0.22, 1, 0.36, 1),
            background-color 0.25s ease !important;
    }

    /* Subtle gold shimmer sweep on hover */
    div[data-baseweb="select"] > div::before {
        content: "";
        position: absolute;
        top: 0;
        left: -120%;
        width: 60%;
        height: 100%;
        background: linear-gradient(
            120deg,
            transparent,
            rgba(212, 175, 55, 0.14),
            transparent
        );
        transition: left 0.55s ease;
        pointer-events: none;
    }

    div[data-baseweb="select"] > div:hover {
        border-color: var(--gold) !important;
        transform: translateY(-1px);
        box-shadow:
            0 6px 18px rgba(0, 0, 0, 0.18),
            0 0 0 1px rgba(212, 175, 55, 0.35) !important;
    }

    div[data-baseweb="select"] > div:hover::before {
        left: 140%;
    }

    /* Active / Open focus glow */
    div[data-baseweb="select"] > div:focus-within {
        border-color: var(--gold) !important;
        box-shadow:
            0 0 0 3px rgba(212, 175, 55, 0.24),
            0 8px 22px rgba(0, 0, 0, 0.22) !important;
        transform: translateY(-1px);
    }

    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: var(--text-primary) !important;
    }

    /* Smooth rotating arrow */
    div[data-baseweb="select"] svg {
        fill: var(--gold) !important;
        color: var(--gold) !important;
        transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1) !important;
    }

    div[data-baseweb="select"]:has(input[aria-expanded="true"]) svg {
        transform: rotate(180deg) !important;
    }

    /* Animated dropdown menu panel */
    ul[role="listbox"] {
        background-color: var(--bg) !important;
        border: 1px solid var(--gold) !important;
        border-radius: 12px !important;
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.32) !important;
        animation: menuSlideIn 0.2s cubic-bezier(0.22, 1, 0.36, 1) !important;
        overflow: hidden;
    }

    ul[role="listbox"] li {
        color: var(--text-primary) !important;
        transition: background-color 0.18s ease, padding-left 0.18s ease !important;
    }

    ul[role="listbox"] li:hover {
        background-color: var(--btn-hover) !important;
        padding-left: 1.25rem !important;
    }

    /* Glass Metrics Strip */
    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin: 1rem 0 1.35rem 0;
    }
    .metric-card {
        background: var(--card-bg);
        backdrop-filter: blur(10px);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    .metric-label {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--text-secondary);
    }
    .metric-value {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.7rem;
        font-weight: 700;
        color: var(--gold-soft);
        line-height: 1.2;
        margin-top: 2px;
        font-variant-numeric: tabular-nums;
    }
    /* Text Area */
    .stTextArea textarea {
        background-color: var(--input-bg) !important;
        border: 1px solid var(--input-border) !important;
        border-radius: 12px !important;
        color: var(--text-primary) !important;
        font-size: 0.98rem !important;
        padding: 14px 16px !important;
        caret-color: var(--gold) !important;
    }
    .stTextArea textarea::placeholder {
        color: var(--placeholder) !important;
    }
    .stTextArea textarea:focus {
        border-color: var(--gold) !important;
        box-shadow: 0 0 0 2px rgba(212, 175, 55, 0.28) !important;
        outline: none !important;
    }
    /* Pill Buttons */
    div.stButton > button {
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.86rem;
        letter-spacing: 0.02em;
        border: 1px solid var(--border);
        background-color: var(--btn-bg);
        color: var(--btn-text);
        padding: 0.5rem 1.1rem;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background-color: var(--btn-hover);
        border-color: var(--gold);
        color: var(--text-primary);
    }
    /* Clear Button (Ruby outline) */
    div[data-testid="stHorizontalBlock"] > div:last-child div.stButton > button {
        background-color: transparent !important;
        border: 1px solid rgba(220, 38, 38, 0.65) !important;
        color: var(--fake-text) !important;
    }
    div[data-testid="stHorizontalBlock"] > div:last-child div.stButton > button:hover {
        background-color: rgba(220, 38, 38, 0.14) !important;
        border-color: #DC2626 !important;
    }
    /* Primary Analyze Button (Burnished Gold) */
    div.stButton > button[kind="primary"] {
        background: var(--primary-bg) !important;
        color: var(--primary-text) !important;
        border: none !important;
        font-weight: 700 !important;
        margin-top: 0.4rem;
        padding: 0.65rem 1.4rem !important;
        box-shadow: 0 6px 20px rgba(212, 175, 55, 0.28);
    }
    div.stButton > button[kind="primary"]:hover {
        opacity: 0.94;
    }
    /* Frosted Verdict Card */
    .verdict-box {
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin: 0.9rem 0 1.15rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .verdict-real {
        background: var(--real-bg);
        border: 1px solid var(--real-border);
        border-left: 5px solid var(--real-border);
    }
    .verdict-fake {
        background: var(--fake-bg);
        border: 1px solid var(--fake-border);
        border-left: 5px solid var(--fake-border);
    }
    .verdict-uncertain {
        background: var(--unc-bg);
        border: 1px solid var(--unc-border);
        border-left: 5px solid var(--unc-border);
    }
    .verdict-meta {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--text-secondary);
    }
    .verdict-label {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.95rem;
        font-weight: 700;
        line-height: 1.15;
        margin-top: 2px;
    }
    .verdict-sub {
        font-size: 0.83rem;
        color: var(--text-secondary);
        margin-top: 4px;
    }
    .verdict-conf {
        text-align: right;
        font-variant-numeric: tabular-nums;
    }
    /* Highlighted Text & LIME Panel */
    .hl-box, .lime-list {
        background: var(--card-bg);
        backdrop-filter: blur(10px);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .hl-box {
        line-height: 1.9;
        font-size: 0.96rem;
        color: var(--text-primary);
        word-wrap: break-word;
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
        color: var(--text-primary);
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .lime-bar-wrap {
        flex: 1;
        min-width: 40px;
        background: var(--bar-track);
        border-radius: 999px;
        height: 9px;
        overflow: hidden;
    }
    .lime-bar {
        height: 100%;
        border-radius: 999px;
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
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 1.3rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 1.1rem 0 0.5rem 0;
    }
    /* Mobile Responsive */
    @media (max-width: 640px) {
        .block-container {
            padding-top: 2.8rem !important;
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
        }
        .hero-card {
            padding: 1.35rem 1.25rem;
        }
        .hero-title {
            font-size: 1.9rem;
        }
        .metrics-grid {
            grid-template-columns: repeat(2, 1fr);
            gap: 8px;
        }
        .metric-value {
            font-size: 1.45rem;
        }
        .verdict-box {
            flex-direction: column;
            align-items: flex-start;
            gap: 0.45rem;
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
            "CBN orders all banks to freeze accounts with balance above N500,000 tonight",
            "Senate passes 2026 appropriation bill after third reading in Abuja",
            "INEC announces voters with Android phones will vote via WhatsApp in 2027",
            "CBN retains monetary policy rate at latest MPC meeting in Abuja",
            "FG declares every Friday a mandatory nationwide public holiday starting next week",
            "Nigeria Customs Service records higher monthly revenue collection at Apapa port",
            "WHO bans paracetamol across Africa claiming it causes memory loss",
            "Lagos State Government opens new Blue Line rail stations to ease commuter traffic",
            "NNPC is giving out N50,000 free petrol vouchers to everyone who clicks this link",
            "NBS releases updated inflation and consumer price index data for Q4 2026",
            "NCC orders automatic deletion of all MTN and Airtel SIM cards not re-linked by 6pm",
            "EFCC recovers over N20 billion in forfeited assets following court rulings",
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
            "Scientists confirm the moon will turn completely invisible for 15 days next week",
            "United Nations hosts climate summit with delegates from over 150 countries",
            "Viral memo claims all smartphones will stop working permanently on Sunday",
            "European Central Bank reports slower inflation across the eurozone",
            "Secret treaty reveals all international flights will be free starting Monday",
            "World Health Organization publishes updated annual global immunization report",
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


def set_random_sample(sample_pool: list[str], current_text: str):
    choices = [s for s in sample_pool if s != current_text]
    st.session_state["news_input"] = random.choice(choices or sample_pool)


def clear_input():
    st.session_state["news_input"] = ""


def render_highlighted_text(raw_text: str, weights_dict: dict) -> str:
    tokens = re.split(r"(\W+)", raw_text)
    out = []
    for tok in tokens:
        safe_tok = html_lib.escape(tok)
        key = tok.lower()
        if key in weights_dict:
            w = weights_dict[key]
            if w > 0:
                bg = "var(--hl-real-bg)"
                bd = "#10B981"
            else:
                bg = "var(--hl-fake-bg)"
                bd = "#DC2626"
            out.append(
                f"<span style='background:{bg}; border-bottom:2px solid {bd}; "
                f"padding:1px 5px; border-radius:4px;'>{safe_tok}</span>"
            )
        else:
            out.append(safe_tok)
    return "".join(out)


# Full-Width Hero Card
st.markdown(
    """
<div class="hero-card">
    <div class="hero-kicker">Editorial NLP &bull; LIME Verification</div>
    <h1 class="hero-title">Fake News Detection System</h1>
    <p class="hero-subtitle">Analyze Nigerian and Global news headlines with calibrated machine learning and word-level attribution.</p>
</div>
""",
    unsafe_allow_html=True,
)

# Inline Controls
c_track, c_model = st.columns(2)
with c_track:
    selected_track_name = st.selectbox("Dataset Track", list(TRACKS.keys()))
track_cfg = TRACKS[selected_track_name]
with c_model:
    selected_model_name = st.selectbox("Model", list(track_cfg["models"].keys()))
metric_key, model_path = track_cfg["models"][selected_model_name]

metrics_data = load_metrics(str(track_cfg["metrics_file"]))
m = metrics_data.get("models", {}).get(metric_key) if metrics_data else None

# Glass Metrics Strip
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

# Text Input
user_text = st.text_area(
    "Headline or article",
    key="news_input",
    height=125,
    placeholder=track_cfg["placeholder"],
    label_visibility="collapsed",
)

# Single Blind Random Sample + Clear
b1, b2 = st.columns([3, 1])
b1.button(
    "Load Random Sample",
    use_container_width=True,
    on_click=set_random_sample,
    args=(track_cfg["samples"], st.session_state["news_input"]),
)
b2.button(
    "Clear",
    use_container_width=True,
    on_click=clear_input,
)

analyze = st.button("Analyze Headline", type="primary", use_container_width=True)

if analyze:
    if not user_text.strip():
        st.warning("Enter a headline or load a random sample first.")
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

        if conf < 65.0:
            v_cls = "verdict-uncertain"
            v_color = "var(--unc-text)"
            v_title = f"Uncertain (Leaning {pred_label})"
            v_sub = "Low confidence — verify this headline with a trusted news source."
        elif pred_label == "Real":
            v_cls = "verdict-real"
            v_color = "var(--real-text)"
            v_title = "Real News"
            v_sub = "Matches statistical patterns of credible headlines in the dataset."
        else:
            v_cls = "verdict-fake"
            v_color = "var(--fake-text)"
            v_title = "Fake News"
            v_sub = "Matches statistical patterns of misleading headlines in the dataset."

        st.markdown(
            f"""
<div class="verdict-box {v_cls}">
    <div>
        <div class="verdict-meta">{selected_track_name} &bull; {selected_model_name}</div>
        <div class="verdict-label" style="color:{v_color};">{v_title}</div>
        <div class="verdict-sub">{v_sub}</div>
    </div>
    <div class="verdict-conf">
        <div class="verdict-meta">Confidence</div>
        <div class="verdict-label" style="color:var(--text-primary);">{conf:.1f}%</div>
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
                color = "#DC2626"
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

st.sidebar.markdown("**About**")
st.sidebar.caption("Dual-track fake news classifier using TF-IDF, Scikit-learn, and LIME explanations.")
if metrics_data:
    st.sidebar.caption(f"Deduplicated rows ({selected_track_name}): **{metrics_data.get('dataset_rows_after_dedup', 'N/A')}**")