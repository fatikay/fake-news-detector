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
    page_title="Fake News Detector | NLP + LIME",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "Dark"

if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""

# Define full adaptive palettes for Dark and Light mode
THEMES = {
    "Dark": {
        "scheme": "dark",
        "bg": "#0F172A",
        "sidebar_bg": "#0B1120",
        "card_bg": "#1E293B",
        "input_bg": "#0B1120",
        "border": "#334155",
        "input_border": "#475569",
        "text_primary": "#F8FAFC",
        "text_secondary": "#94A3B8",
        "placeholder": "#64748B",
        "btn_bg": "#334155",
        "btn_hover": "#475569",
        "btn_text": "#F8FAFC",
        "accent": "#3B82F6",
        "accent_hover": "#2563EB",
        "chevron": "#60A5FA",
        "m_acc": "#60A5FA",
        "m_f1": "#A78BFA",
        "m_pre": "#34D399",
        "m_rec": "#FBBF24",
        "real_bg": "#052E16",
        "real_border": "#10B981",
        "real_text": "#22C55E",
        "fake_bg": "#450A0A",
        "fake_border": "#EF4444",
        "fake_text": "#F87171",
        "unc_bg": "#451A03",
        "unc_border": "#F59E0B",
        "unc_text": "#FBBF24",
        "verdict_sub": "#CBD5E1",
        "bar_track": "#0F172A",
        "hl_real_bg": "rgba(16, 185, 129, 0.22)",
        "hl_fake_bg": "rgba(239, 68, 68, 0.24)",
    },
    "Light": {
        "scheme": "light",
        "bg": "#F8FAFC",
        "sidebar_bg": "#F1F5F9",
        "card_bg": "#FFFFFF",
        "input_bg": "#F8FAFC",
        "border": "#E2E8F0",
        "input_border": "#CBD5E1",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "placeholder": "#94A3B8",
        "btn_bg": "#E2E8F0",
        "btn_hover": "#CBD5E1",
        "btn_text": "#0F172A",
        "accent": "#2563EB",
        "accent_hover": "#1D4ED8",
        "chevron": "#2563EB",
        "m_acc": "#2563EB",
        "m_f1": "#7C3AED",
        "m_pre": "#059669",
        "m_rec": "#D97706",
        "real_bg": "#ECFDF5",
        "real_border": "#10B981",
        "real_text": "#047857",
        "fake_bg": "#FEF2F2",
        "fake_border": "#EF4444",
        "fake_text": "#B91C1C",
        "unc_bg": "#FFFBEB",
        "unc_border": "#F59E0B",
        "unc_text": "#B45309",
        "verdict_sub": "#334155",
        "bar_track": "#E2E8F0",
        "hl_real_bg": "rgba(16, 185, 129, 0.18)",
        "hl_fake_bg": "rgba(239, 68, 68, 0.16)",
    },
}

# Top Header + Theme Toggle
h_left, h_right = st.columns([4, 1.3])
with h_right:
    st.selectbox(
        "Theme",
        ["Dark", "Light"],
        key="theme_mode",
        label_visibility="collapsed",
    )

t = THEMES[st.session_state["theme_mode"]]

# Inject adaptive CSS for the active theme
st.markdown(
    f"""
<style>
    :root {{
        color-scheme: {t['scheme']};
    }}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
        background-color: {t['bg']} !important;
        color: {t['text_primary']} !important;
    }}
    section[data-testid="stSidebar"] {{
        background-color: {t['sidebar_bg']} !important;
        border-right: 1px solid {t['border']};
    }}
    .block-container {{
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 860px;
    }}
    /* Header */
    .app-header {{
        border-bottom: 1px solid {t['border']};
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
    }}
    .app-kicker {{
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {t['text_secondary']};
        margin-bottom: 0.3rem;
    }}
    .app-title {{
        font-size: 1.8rem;
        font-weight: 700;
        color: {t['text_primary']};
        margin: 0;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }}
    .app-subtitle {{
        font-size: 0.92rem;
        color: {t['text_secondary']};
        margin-top: 0.35rem;
        margin-bottom: 0;
    }}
    /* Labels for selectboxes & text area */
    label[data-testid="stWidgetLabel"] p {{
        color: {t['text_secondary']} !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
    }}
    /* General markdown captions/text */
    [data-testid="stCaptionContainer"] p,
    .stMarkdown p {{
        color: {t['text_secondary']};
    }}
    /* Dropdowns */
    div[data-baseweb="select"] > div {{
        background-color: {t['card_bg']} !important;
        border: 1px solid {t['input_border']} !important;
        border-radius: 8px !important;
        color: {t['text_primary']} !important;
    }}
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {{
        color: {t['text_primary']} !important;
    }}
    div[data-baseweb="select"] svg {{
        fill: {t['chevron']} !important;
        color: {t['chevron']} !important;
    }}
    ul[role="listbox"] {{
        background-color: {t['card_bg']} !important;
        border: 1px solid {t['input_border']} !important;
    }}
    ul[role="listbox"] li {{
        color: {t['text_primary']} !important;
    }}
    ul[role="listbox"] li:hover {{
        background-color: {t['btn_hover']} !important;
    }}
    /* Metrics Strip with tinted numbers */
    .metrics-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin: 1rem 0 1.4rem 0;
    }}
    .metric-card {{
        background: {t['card_bg']};
        border: 1px solid {t['border']};
        border-radius: 8px;
        padding: 0.8rem 0.95rem;
    }}
    .metric-label {{
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {t['text_secondary']};
    }}
    .metric-value {{
        font-size: 1.3rem;
        font-weight: 700;
        margin-top: 2px;
        font-variant-numeric: tabular-nums;
    }}
    .m-acc {{ color: {t['m_acc']}; }}
    .m-f1  {{ color: {t['m_f1']}; }}
    .m-pre {{ color: {t['m_pre']}; }}
    .m-rec {{ color: {t['m_rec']}; }}
    /* Text Area */
    .stTextArea textarea {{
        background-color: {t['input_bg']} !important;
        border: 1px solid {t['input_border']} !important;
        border-radius: 8px !important;
        color: {t['text_primary']} !important;
        font-size: 0.96rem !important;
        padding: 12px 14px !important;
        caret-color: {t['accent']} !important;
    }}
    .stTextArea textarea::placeholder {{
        color: {t['placeholder']} !important;
    }}
    .stTextArea textarea:focus {{
        border-color: {t['accent']} !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.3) !important;
        outline: none !important;
    }}
    /* Sample Buttons */
    div.stButton > button {{
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.88rem;
        border: 1px solid {t['input_border']};
        background-color: {t['btn_bg']};
        color: {t['btn_text']};
        transition: all 0.15s ease;
    }}
    div.stButton > button:hover {{
        background-color: {t['btn_hover']};
        border-color: {t['input_border']};
        color: {t['btn_text']};
    }}
    /* Clear Button (subtle red outline) */
    div[data-testid="stHorizontalBlock"] > div:last-child div.stButton > button {{
        background-color: transparent !important;
        border: 1px solid #EF4444 !important;
        color: {t['fake_text']} !important;
    }}
    div[data-testid="stHorizontalBlock"] > div:last-child div.stButton > button:hover {{
        background-color: rgba(239, 68, 68, 0.12) !important;
        border-color: #EF4444 !important;
    }}
    /* Primary Analyze Button */
    div.stButton > button[kind="primary"] {{
        background-color: {t['accent']} !important;
        color: #FFFFFF !important;
        border: 1px solid {t['accent']} !important;
        font-weight: 700 !important;
        margin-top: 0.35rem;
    }}
    div.stButton > button[kind="primary"]:hover {{
        background-color: {t['accent_hover']} !important;
        border-color: {t['accent_hover']} !important;
        color: #FFFFFF !important;
    }}
    /* Verdict Boxes */
    .verdict-box {{
        border-radius: 8px;
        padding: 1.15rem 1.35rem;
        margin: 0.85rem 0 1.1rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }}
    .verdict-real {{
        background-color: {t['real_bg']};
        border: 1px solid {t['real_border']};
        border-left: 5px solid {t['real_border']};
    }}
    .verdict-fake {{
        background-color: {t['fake_bg']};
        border: 1px solid {t['fake_border']};
        border-left: 5px solid {t['fake_border']};
    }}
    .verdict-uncertain {{
        background-color: {t['unc_bg']};
        border: 1px solid {t['unc_border']};
        border-left: 5px solid {t['unc_border']};
    }}
    .verdict-meta {{
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {t['text_secondary']};
    }}
    .verdict-label {{
        font-size: 1.45rem;
        font-weight: 700;
        margin-top: 2px;
    }}
    .verdict-sub {{
        font-size: 0.82rem;
        color: {t['verdict_sub']};
        margin-top: 3px;
    }}
    .verdict-conf {{
        text-align: right;
        font-variant-numeric: tabular-nums;
    }}
    /* Highlighted Text */
    .hl-box {{
        background: {t['card_bg']};
        border: 1px solid {t['border']};
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        line-height: 1.85;
        font-size: 0.96rem;
        color: {t['text_primary']};
        margin-bottom: 1rem;
        word-wrap: break-word;
    }}
    /* LIME Bars */
    .lime-list {{
        background: {t['card_bg']};
        border: 1px solid {t['border']};
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }}
    .lime-row {{
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 9px;
        font-size: 0.85rem;
    }}
    .lime-row:last-child {{
        margin-bottom: 0;
    }}
    .lime-word {{
        width: 112px;
        flex-shrink: 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        color: {t['text_primary']};
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }}
    .lime-bar-wrap {{
        flex: 1;
        min-width: 40px;
        background: {t['bar_track']};
        border-radius: 4px;
        height: 9px;
        overflow: hidden;
    }}
    .lime-bar {{
        height: 100%;
        border-radius: 4px;
    }}
    .lime-val {{
        width: 84px;
        flex-shrink: 0;
        text-align: right;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.78rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }}
    .section-title {{
        font-size: 0.95rem;
        font-weight: 600;
        color: {t['text_primary']};
        margin: 1.1rem 0 0.5rem 0;
    }}
    /* Mobile Responsive */
    @media (max-width: 640px) {{
        .block-container {{
            padding-top: 1.2rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }}
        .app-title {{
            font-size: 1.42rem;
        }}
        .metrics-grid {{
            grid-template-columns: repeat(2, 1fr);
            gap: 8px;
        }}
        .metric-value {{
            font-size: 1.12rem;
        }}
        .verdict-box {{
            flex-direction: column;
            align-items: flex-start;
            gap: 0.4rem;
        }}
        .verdict-conf {{
            text-align: left;
        }}
        .lime-word {{
            width: 82px;
            font-size: 0.78rem;
        }}
        .lime-val {{
            width: 72px;
            font-size: 0.72rem;
        }}
    }}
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
        "samples_fake": [
            "Government introduces N5,000 fine for speaking pidgin in public",
            "CBN orders all banks to freeze accounts with balance above N500,000 tonight",
            "INEC announces voters with Android phones will vote via WhatsApp in 2027",
            "FG declares every Friday a mandatory nationwide public holiday starting next week",
            "WHO bans paracetamol across Africa claiming it causes memory loss",
            "NNPC is giving out N50,000 free petrol vouchers to everyone who clicks this link",
            "NCC orders automatic deletion of all MTN and Airtel SIM cards not re-linked by 6pm",
        ],
        "samples_real": [
            "INEC releases official timetable for the 2027 general elections",
            "Senate passes 2026 appropriation bill after third reading in Abuja",
            "CBN retains monetary policy rate at latest MPC meeting in Abuja",
            "Nigeria Customs Service records higher monthly revenue collection at Apapa port",
            "Lagos State Government opens new Blue Line rail stations to ease commuter traffic",
            "NBS releases updated inflation and consumer price index data for Q4 2026",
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
        "samples_fake": [
            "BREAKING: Secret alien base discovered under the White House lawn",
            "Scientists confirm the moon will turn completely invisible for 15 days next week",
            "Viral memo claims all smartphones will stop working permanently on Sunday",
            "Secret treaty reveals all international flights will be free starting Monday",
        ],
        "samples_real": [
            "Reuters: Federal Reserve leaves benchmark interest rates unchanged",
            "United Nations hosts climate summit with delegates from over 150 countries",
            "European Central Bank reports slower inflation across the eurozone",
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
                bg = t["hl_real_bg"]
                bd = "#10B981"
            else:
                bg = t["hl_fake_bg"]
                bd = "#EF4444"
            out.append(
                f"<span style='background:{bg}; border-bottom:2px solid {bd}; "
                f"padding:1px 4px; border-radius:3px;'>{safe_tok}</span>"
            )
        else:
            out.append(safe_tok)
    return "".join(out)


# Render Header inside left column
with h_left:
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
b1.button(
    "Random Fake Sample",
    use_container_width=True,
    on_click=set_random_sample,
    args=(track_cfg["samples_fake"], st.session_state["news_input"]),
)
b2.button(
    "Random Real Sample",
    use_container_width=True,
    on_click=set_random_sample,
    args=(track_cfg["samples_real"], st.session_state["news_input"]),
)
b3.button(
    "Clear",
    use_container_width=True,
    on_click=clear_input,
)

analyze = st.button("Analyze Text", type="primary", use_container_width=True)

if analyze:
    if not user_text.strip():
        st.warning("Enter a headline or select a random sample first.")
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
            v_color = t["unc_text"]
            v_title = f"Uncertain (Leaning {pred_label})"
            v_sub = "Low confidence — verify this headline with a trusted news source."
        elif pred_label == "Real":
            v_cls = "verdict-real"
            v_color = t["real_text"]
            v_title = "Real News"
            v_sub = "Matches statistical patterns of credible headlines in the dataset."
        else:
            v_cls = "verdict-fake"
            v_color = t["fake_text"]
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
        <div class="verdict-label" style="color:{t['text_primary']};">{conf:.1f}%</div>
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