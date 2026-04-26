"""
FraudSentinel Dashboard 

Layout
------
  Sidebar        → pipeline parameters + action buttons
  Top strip      → live pipeline status (pulsing dots) + animated KPIs
  Tabs           → Overview · Simulation · AutoML · Policy (GA) · GAN Attack

The GAN tab has a SIDE-BY-SIDE before/after comparison that shows the
full impact of the adversarial attack in a single screen.

"""

from __future__ import annotations

import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st



# PAGE CONFIG 
st.set_page_config(
    page_title="FraudSentinel",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)



# DESIGN TOKENS  —  Linear / Vercel palette
BG          = "#08090C"     # near-black page
BG_RAISED   = "#0E1014"     # cards
BG_HOVER    = "#14171D"     # hover
BORDER      = "#1F232C"     # subtle line
BORDER_SOFT = "#15181F"

TEXT        = "#EDEEF0"     # primary
TEXT_MUTED  = "#8A8F9B"     # secondary
TEXT_DIM    = "#4A4F5B"     # tertiary

ACCENT      = "#7C5CFF"     # indigo/violet primary (Linear-ish)
ACCENT_SOFT = "rgba(124,92,255,0.12)"
ACCENT_LINE = "rgba(124,92,255,0.35)"

SUCCESS     = "#3DD68C"
WARN        = "#FFB454"
DANGER      = "#FF5C7A"
INFO        = "#5BC0EB"


PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(
        family="'Inter', 'SF Pro Display', -apple-system, sans-serif",
        color=TEXT, size=12,
    ),
    xaxis=dict(
        gridcolor=BORDER_SOFT, zerolinecolor=BORDER_SOFT,
        tickfont=dict(color=TEXT_MUTED, size=10),
        title=dict(font=dict(color=TEXT_MUTED, size=11)),
    ),
    yaxis=dict(
        gridcolor=BORDER_SOFT, zerolinecolor=BORDER_SOFT,
        tickfont=dict(color=TEXT_MUTED, size=10),
        title=dict(font=dict(color=TEXT_MUTED, size=11)),
    ),
    legend=dict(
        bgcolor="rgba(14,16,20,0.85)",
        bordercolor=BORDER, borderwidth=1,
        font=dict(color=TEXT_MUTED, size=10),
    ),
    margin=dict(l=20, r=20, t=30, b=30),
    hoverlabel=dict(
        bgcolor=BG_RAISED, bordercolor=BORDER,
        font=dict(family="'JetBrains Mono', monospace", color=TEXT, size=11),
    ),
)



# GLOBAL CSS

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Base ──────────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"], .main {{
    background: {BG} !important;
    color: {TEXT} !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
    font-feature-settings: "ss01", "cv11";
}}
[data-testid="stHeader"] {{ background: transparent !important; }}
[data-testid="stToolbar"] {{ display: none !important; }}
[data-testid="stDecoration"] {{ display: none !important; }}
#MainMenu, footer {{ visibility: hidden; }}

.block-container {{
    padding: 1.2rem 2.2rem 3rem 2.2rem !important;
    max-width: 1600px !important;
}}

/* Soft radial glow behind the whole app (Vercel vibe) */
[data-testid="stAppViewContainer"]::before {{
    content: "";
    position: fixed;
    top: -20%; left: 50%;
    width: 120%; height: 60%;
    transform: translateX(-50%);
    background: radial-gradient(ellipse at center,
                rgba(124,92,255,0.08) 0%,
                rgba(124,92,255,0.02) 30%,
                transparent 60%);
    pointer-events: none;
    z-index: 0;
}}

/* ── Sidebar ───────────────────────────────────────────── */
[data-testid="stSidebar"] {{
    background: {BG_RAISED} !important;
    border-right: 1px solid {BORDER} !important;
}}
[data-testid="stSidebar"] * {{ color: {TEXT} !important; }}
[data-testid="stSidebarContent"] {{ padding: 1.5rem 1.1rem !important; }}

/* ── Typography helpers ────────────────────────────────── */
.eyebrow {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.64rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {TEXT_DIM};
    margin: 0 0 0.6rem 0;
}}
.h1 {{
    font-size: 1.7rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: {TEXT};
    margin: 0;
    background: linear-gradient(180deg, {TEXT} 0%, {TEXT_MUTED} 140%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}}
.h2 {{
    font-size: 1rem;
    font-weight: 500;
    color: {TEXT};
    margin: 0 0 0.2rem 0;
}}
.subtle {{ color: {TEXT_MUTED}; font-size: 0.82rem; line-height: 1.55; }}
.dim    {{ color: {TEXT_DIM}; font-size: 0.75rem; }}

/* ── Cards ─────────────────────────────────────────────── */
.card {{
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    position: relative;
    transition: border-color 0.2s ease, transform 0.2s ease;
}}
.card:hover {{ border-color: {BORDER}; }}

.card-glow {{
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    position: relative;
    overflow: hidden;
}}
.card-glow::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg,
                transparent, {ACCENT_LINE}, transparent);
}}

/* ── Tabs ──────────────────────────────────────────────── */
[data-testid="stTabs"] {{
    margin-top: 0.4rem;
}}
[data-testid="stTabs"] [role="tablist"] {{
    gap: 4px;
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 5px;
    width: fit-content;
}}
[data-testid="stTabs"] [role="tab"] {{
    background: transparent !important;
    border: 1px solid transparent !important;
    color: {TEXT_MUTED} !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em !important;
    padding: 0.55rem 1.1rem !important;
    border-radius: 8px !important;
    transition: all 0.15s ease !important;
}}
[data-testid="stTabs"] [role="tab"]:hover {{
    background: {BG_HOVER} !important;
    color: {TEXT} !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
    background: {BG_HOVER} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    box-shadow: 0 0 0 1px {ACCENT_SOFT}, 0 8px 24px -12px {ACCENT_SOFT};
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ display: none !important; }}
[data-testid="stTabs"] [data-baseweb="tab-border"]    {{ display: none !important; }}
[data-testid="stTabs"] [data-baseweb="tab-panel"] {{ padding-top: 1.4rem; }}

/* ── Buttons ───────────────────────────────────────────── */
.stButton > button {{
    background: {BG_HOVER} !important;
    border: 1px solid {BORDER} !important;
    color: {TEXT} !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 0.6rem 1rem !important;
    width: 100% !important;
    transition: all 0.15s ease !important;
}}
.stButton > button:hover {{
    border-color: {ACCENT_LINE} !important;
    background: {BG_HOVER} !important;
    box-shadow: 0 0 0 3px {ACCENT_SOFT};
    transform: translateY(-1px);
}}
.stButton > button:disabled {{
    opacity: 0.35 !important;
    cursor: not-allowed !important;
    transform: none !important;
    box-shadow: none !important;
}}
.primary-btn > div > button {{
    background: {ACCENT} !important;
    border-color: {ACCENT} !important;
    color: white !important;
}}
.primary-btn > div > button:hover {{
    background: #8B6BFF !important;
    box-shadow: 0 0 0 4px {ACCENT_SOFT}, 0 8px 20px -8px rgba(124,92,255,0.4) !important;
}}
.danger-btn > div > button {{
    border-color: rgba(255,92,122,0.3) !important;
    color: {DANGER} !important;
}}
.danger-btn > div > button:hover {{
    border-color: {DANGER} !important;
    background: rgba(255,92,122,0.08) !important;
    box-shadow: 0 0 0 3px rgba(255,92,122,0.12) !important;
}}

/* ── Sliders ───────────────────────────────────────────── */
[data-testid="stSlider"] [role="slider"] {{
    background: {ACCENT} !important;
    border: 2px solid {BG_RAISED} !important;
    box-shadow: 0 0 0 1px {ACCENT_LINE} !important;
}}
[data-testid="stSlider"] > div > div > div > div {{
    background: {ACCENT} !important;
}}
[data-testid="stSlider"] label {{
    color: {TEXT_MUTED} !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
}}

/* ── Horizontal rule ───────────────────────────────────── */
hr {{
    border: none !important;
    border-top: 1px solid {BORDER} !important;
    margin: 1.1rem 0 !important;
}}

/* ── KPI card (custom, animated) ───────────────────────── */
.kpi {{
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    position: relative;
    overflow: hidden;
}}
.kpi::after {{
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse at top right,
                {ACCENT_SOFT} 0%, transparent 55%);
    pointer-events: none;
    opacity: 0.7;
}}
.kpi-label {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {TEXT_DIM};
    margin: 0 0 0.45rem 0;
}}
.kpi-value {{
    font-size: 1.75rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: {TEXT};
    margin: 0;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}}
.kpi-delta {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    margin-top: 0.35rem;
    color: {TEXT_MUTED};
}}
.kpi-delta.up   {{ color: {DANGER}; }}
.kpi-delta.down {{ color: {SUCCESS}; }}

/* ── Pulsing status dots ──────────────────────────────── */
.status-strip {{
    display: flex;
    gap: 1.8rem;
    align-items: center;
    padding: 0.8rem 1.3rem;
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
.status-item {{
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}}
.dot {{
    width: 8px; height: 8px;
    border-radius: 50%;
    background: {TEXT_DIM};
    position: relative;
}}
.dot.live {{
    background: {SUCCESS};
    box-shadow: 0 0 0 0 rgba(61,214,140,0.7);
    animation: pulse 1.8s cubic-bezier(0.4, 0, 0.6, 1) infinite;
}}
.dot.warn {{
    background: {WARN};
    box-shadow: 0 0 0 0 rgba(255,180,84,0.7);
    animation: pulse-warn 1.8s cubic-bezier(0.4, 0, 0.6, 1) infinite;
}}
.dot.danger {{
    background: {DANGER};
    box-shadow: 0 0 0 0 rgba(255,92,122,0.7);
    animation: pulse-danger 1.2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
}}
.status-item .label {{ color: {TEXT_MUTED}; }}
.status-item.active .label {{ color: {TEXT}; }}

@keyframes pulse {{
    0%   {{ box-shadow: 0 0 0 0   rgba(61,214,140,0.6); }}
    70%  {{ box-shadow: 0 0 0 8px rgba(61,214,140,0); }}
    100% {{ box-shadow: 0 0 0 0   rgba(61,214,140,0); }}
}}
@keyframes pulse-warn {{
    0%   {{ box-shadow: 0 0 0 0   rgba(255,180,84,0.6); }}
    70%  {{ box-shadow: 0 0 0 8px rgba(255,180,84,0); }}
    100% {{ box-shadow: 0 0 0 0   rgba(255,180,84,0); }}
}}
@keyframes pulse-danger {{
    0%   {{ box-shadow: 0 0 0 0   rgba(255,92,122,0.7); }}
    70%  {{ box-shadow: 0 0 0 10px rgba(255,92,122,0); }}
    100% {{ box-shadow: 0 0 0 0   rgba(255,92,122,0); }}
}}

/* ── Wordmark ──────────────────────────────────────────── */
.wordmark {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: {TEXT};
}}
.wordmark .mark {{
    width: 22px; height: 22px;
    border-radius: 6px;
    background: linear-gradient(135deg, {ACCENT} 0%, #C39BFF 100%);
    box-shadow: 0 0 24px rgba(124,92,255,0.4);
}}
.wordmark .tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: {TEXT_DIM};
    letter-spacing: 0.1em;
    margin-top: 2px;
    text-transform: uppercase;
}}

/* ── Empty state box ──────────────────────────────────── */
.empty {{
    height: 320px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: {BG_RAISED};
    border: 1px dashed {BORDER};
    border-radius: 14px;
    color: {TEXT_DIM};
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    gap: 0.4rem;
}}
.empty .icon {{ font-size: 1.4rem; opacity: 0.5; }}

/* ── Dataframes ───────────────────────────────────────── */
[data-testid="stDataFrame"] {{
    border: 1px solid {BORDER} !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}}

/* ── Spinner ──────────────────────────────────────────── */
[data-testid="stSpinner"] > div {{ color: {ACCENT} !important; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# HELPERS


def fmt_cost(v) -> str:
    if v is None:
        return "—"
    av = abs(v)
    sign = "-" if v < 0 else ""
    if av >= 1_000_000: return f"{sign}${av/1_000_000:.2f}M"
    if av >= 1_000:     return f"{sign}${av/1_000:.1f}K"
    return f"{sign}${av:.0f}"


def animated_number(value: float, decimals: int = 0, prefix: str = "",
                    suffix: str = "", duration_ms: int = 900) -> str:
    """
    Render a KPI value as static HTML.

    NOTE: An earlier version of this function tried to count up using an
    inline <script> tag, but Streamlit sanitises <script> out of markdown
    for security reasons — the script never ran and the counter stuck at
    zero.  The real alternative (components.html) renders in an iframe
    that breaks the card's CSS.  Static values are the correct tradeoff:
    you see real numbers, formatted cleanly, tabular-aligned.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return '<p class="kpi-value">—</p>'

    # Format with thousands separators for integers, fixed decimals otherwise
    if decimals == 0:
        formatted = f"{prefix}{value:,.0f}{suffix}"
    else:
        formatted = f"{prefix}{value:,.{decimals}f}{suffix}"

    return f'<p class="kpi-value">{formatted}</p>'


def kpi_card(label: str, value_html: str, delta: str | None = None,
             delta_dir: str = "") -> str:
    delta_html = ""
    if delta:
        cls = f"kpi-delta {delta_dir}"
        delta_html = f'<div class="{cls}">{html.escape(delta)}</div>'
    return (
        f'<div class="kpi">'
        f'  <p class="kpi-label">{html.escape(label)}</p>'
        f'  {value_html}'
        f'  {delta_html}'
        f'</div>'
    )


def empty_state(msg: str, height: int = 320) -> None:
    st.markdown(
        f'<div class="empty" style="height:{height}px;">'
        f'<div class="icon">◇</div>{html.escape(msg)}</div>',
        unsafe_allow_html=True,
    )


def section_label(text: str) -> None:
    st.markdown(f'<p class="eyebrow">{html.escape(text)}</p>',
                unsafe_allow_html=True)



# SESSION STATE

DEFAULTS = dict(
    df              = None,
    df_scored       = None,
    guard_model     = None,
    report          = None,      # AutoML report from train_risk_model
    ga_result       = None,
    cost_result     = None,      # current cost_result (post-GAN if attacked)
    cost_pre_gan    = None,      # FULL cost_result snapshot before attack
    df_pre_gan      = None,      # df_scored snapshot before attack
    generator       = None,
    sim_done        = False,
    ga_done         = False,
    gan_done        = False,
    gan_attacked    = False,
)
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)



# SIDEBAR — controls

with st.sidebar:
    st.markdown(
        '<div class="wordmark">'
        '  <div class="mark"></div>'
        '  <div>FraudSentinel'
        '    <div class="tag">MOBILE MONEY INTELLIGENCE</div>'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    section_label("Simulation")
    n_clients = st.slider("Users", 100, 1000, 300, 50)
    fraud_rate = st.slider("Fraud Rate (%)", 1, 30, 10, 1) / 100.0
    n_steps   = st.slider("Hours Simulated", 100, 720, 720, 100)

    st.markdown("---")
    section_label("Genetic Optimizer")
    ga_generations = st.slider("Generations", 10, 150, 50, 10)
    ga_pop_size    = st.slider("Population", 10, 60, 20, 5)

    st.markdown("---")
    section_label("GAN Attacker")
    gan_epochs  = st.slider("Training Epochs", 50, 300, 150, 50)
    gan_samples = st.slider("Stealth Samples", 50, 500, 200, 50)

    st.markdown("---")
    section_label("Pipeline")

    st.markdown('<div class="primary-btn">', unsafe_allow_html=True)
    run_sim = st.button("Run Simulation")
    st.markdown('</div>', unsafe_allow_html=True)

    run_ga = st.button("Optimize Policy", disabled=not st.session_state.sim_done)

    st.markdown('<div class="danger-btn">', unsafe_allow_html=True)
    run_gan = st.button("Trigger GAN Attack", disabled=not st.session_state.ga_done)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.sim_done:
        st.markdown("---")
        if st.button("Reset"):
            for k, v in DEFAULTS.items():
                st.session_state[k] = v
            st.rerun()



# PIPELINE CALLBACKS

if run_sim:
    with st.spinner("Simulating transactions and training Guard..."):
        from simulator   import MoMTSimSimulator
        from risk_scorer import train_risk_model, score_dataframe
        from cost_engine import CostEngine

        sim = MoMTSimSimulator(
            n_clients=n_clients, n_steps=n_steps,
            fraud_rate=fraud_rate, seed=1000,
        )
        df = sim.run(verbose=False)
        model, report = train_risk_model(df)
        df_scored = score_dataframe(model, df)

        engine = CostEngine()
        cost_result = engine.calculate_total_cost(
            actual_labels = df_scored["isFraud"].values,
            risk_scores   = df_scored["risk_score"].values,
            amounts       = df_scored["amount"].values,
            t_low=0.30, t_high=0.70,
        )

    st.session_state.update(
        df=df, df_scored=df_scored, guard_model=model, report=report,
        cost_result=cost_result, sim_done=True,
        ga_done=False, gan_done=False, gan_attacked=False,
        ga_result=None, cost_pre_gan=None, df_pre_gan=None,
    )
    st.rerun()


if run_ga and st.session_state.sim_done:
    with st.spinner("Evolving optimal policy..."):
        from ga_optimizer import PolicyOptimizer
        from cost_engine  import CostEngine

        df_s = st.session_state.df_scored
        opt  = PolicyOptimizer(
            actual_labels = df_s["isFraud"].values,
            risk_scores   = df_s["risk_score"].values,
            amounts       = df_s["amount"].values,
            pop_size      = ga_pop_size,
            n_generations = ga_generations,
            mutation_rate = 0.15,
            seed=42,
        )
        ga_result = opt.run(verbose=False)

        engine = CostEngine()
        cost_result = engine.calculate_total_cost(
            actual_labels = df_s["isFraud"].values,
            risk_scores   = df_s["risk_score"].values,
            amounts       = df_s["amount"].values,
            t_low  = ga_result["best_t_low"],
            t_high = ga_result["best_t_high"],
        )

    st.session_state.update(
        ga_result=ga_result, cost_result=cost_result,
        ga_done=True, gan_done=False, gan_attacked=False,
        cost_pre_gan=None, df_pre_gan=None,
    )
    st.rerun()


if run_gan and st.session_state.ga_done:
    # Preserve full pre-attack snapshots for the before/after comparison
    st.session_state.cost_pre_gan = st.session_state.cost_result
    st.session_state.df_pre_gan   = st.session_state.df_scored.copy()

    with st.spinner("Training adversarial GAN attacker..."):
        from gan_attacker import (
            fit_scaler, train_generator, inject_stealth_fraud,
        )
        from risk_scorer import score_dataframe
        from cost_engine import CostEngine

        df_s  = st.session_state.df_scored
        guard = st.session_state.guard_model

        fit_scaler(df_s)
        generator = train_generator(
            guard, df_s,
            n_epochs=gan_epochs, batch_size=64,
            lr=1e-3, target_risk=0.30,
        )

    with st.spinner("Injecting stealth fraud..."):
        df_attacked = inject_stealth_fraud(generator, df_s, num_samples=gan_samples)
        df_attacked = score_dataframe(guard, df_attacked)

        ga_result = st.session_state.ga_result
        engine = CostEngine()
        cost_after = engine.calculate_total_cost(
            actual_labels = df_attacked["isFraud"].values,
            risk_scores   = df_attacked["risk_score"].values,
            amounts       = df_attacked["amount"].values,
            t_low  = ga_result["best_t_low"],
            t_high = ga_result["best_t_high"],
        )

    st.session_state.update(
        df_scored=df_attacked, generator=generator,
        cost_result=cost_after, gan_done=True, gan_attacked=True,
    )
    st.rerun()



# HEADER

head_l, head_r = st.columns([3, 2])
with head_l:
    st.markdown('<p class="eyebrow">FRAUDSENTINEL / DASHBOARD</p>',
                unsafe_allow_html=True)
    st.markdown('<p class="h1">Mobile money intelligence</p>',
                unsafe_allow_html=True)
    st.markdown(
        '<p class="subtle" style="max-width:560px;">'
        'A full adversarial fraud-detection pipeline: MoMTSim simulation, '
        'AutoML risk scoring, genetic policy optimisation, and a GAN '
        'attacker that learns to evade the system.'
        '</p>',
        unsafe_allow_html=True,
    )

with head_r:
    stages = [
        ("SIMULATOR", st.session_state.sim_done, False),
        ("AUTOML",    st.session_state.sim_done, False),
        ("POLICY",    st.session_state.ga_done,  False),
        ("GAN",       st.session_state.gan_done, st.session_state.gan_attacked),
    ]
    dots_html = '<div class="status-strip">'
    for label, done, danger in stages:
        if danger:
            cls = "dot danger"
            item_cls = "status-item active"
        elif done:
            cls = "dot live"
            item_cls = "status-item active"
        else:
            cls = "dot"
            item_cls = "status-item"
        dots_html += (
            f'<div class="{item_cls}">'
            f'<span class="{cls}"></span>'
            f'<span class="label">{label}</span>'
            f'</div>'
        )
    dots_html += '</div>'
    st.markdown(
        f'<div style="margin-top: 1rem;">{dots_html}</div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)



# KPI STRIP

cr  = st.session_state.cost_result
dfS = st.session_state.df_scored
gaN = st.session_state.ga_result
rep = st.session_state.report

total_cost = cr["total_cost"] if cr else None

fraud_caught_pct   = None   # BLOCK + REVIEW  (lenient — "caught by system")
hard_block_pct     = None   # BLOCK only      (strict — "auto-blocked")
cust_sat_pct       = None
if cr:
    conf = cr["confusion"]
    tp, fn = conf["true_positives"], conf["false_negatives"]
    fp, tn = conf["false_positives"], conf["true_negatives"]
    rv_fraud = conf.get("reviews_fraud", 0)
    rv_legit = conf.get("reviews_legit", 0)

    # Total frauds in the dataset (BLOCK + REVIEW + APPROVE frauds)
    total_frauds = tp + rv_fraud + fn
    if total_frauds > 0:
        fraud_caught_pct = 100 * (tp + rv_fraud) / total_frauds   # lenient
        hard_block_pct   = 100 * tp / total_frauds                # strict

    # Customer satisfaction = legitimate transactions NOT blocked (APPROVE + REVIEW)
    # (review is a small inconvenience but not a hard block)
    total_legit = tn + rv_legit + fp
    if total_legit > 0:
        cust_sat_pct = 100 * (tn + rv_legit) / total_legit

n_rows    = len(dfS) if dfS is not None else None

# Delta vs pre-GAN baseline
cost_delta_str = None
cost_delta_dir = ""
if st.session_state.gan_attacked and st.session_state.cost_pre_gan:
    diff = cr["total_cost"] - st.session_state.cost_pre_gan["total_cost"]
    cost_delta_str = f"{'▲' if diff < 0 else '▼'} {fmt_cost(diff)} vs pre-attack"
    # cost is negative — more negative = worse
    cost_delta_dir = "up" if diff < 0 else "down"

k1, k2, k3, k4 = st.columns(4)

with k1:
    val_html = (animated_number(abs(total_cost), decimals=0, prefix="$")
                if total_cost is not None else '<p class="kpi-value">—</p>')
    st.markdown(
        kpi_card("Total Loss", val_html, cost_delta_str, cost_delta_dir),
        unsafe_allow_html=True,
    )
with k2:
    val_html = (animated_number(fraud_caught_pct, decimals=1, suffix="%")
                if fraud_caught_pct is not None else '<p class="kpi-value">—</p>')
    st.markdown(kpi_card("Fraud Caught (BLOCK + REVIEW)", val_html), unsafe_allow_html=True)
with k3:
    val_html = (animated_number(hard_block_pct, decimals=1, suffix="%")
                if hard_block_pct is not None else '<p class="kpi-value">—</p>')
    st.markdown(kpi_card("Hard Block Rate (BLOCK only)", val_html), unsafe_allow_html=True)
with k4:
    val_html = (animated_number(cust_sat_pct, decimals=1, suffix="%")
                if cust_sat_pct is not None else '<p class="kpi-value">—</p>')
    st.markdown(kpi_card("Customer Satisfaction", val_html), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# TABS

tab_overview, tab_sim, tab_automl, tab_ga, tab_gan = st.tabs([
    "Overview", "Simulator", "AutoML", "Policy", "GAN Attack",
])


# ============= TAB 1: OVERVIEW =============
with tab_overview:
    if dfS is None:
        empty_state("Run the simulation to populate the dashboard", 380)
    else:
        c1, c2 = st.columns([3, 2], gap="large")

        with c1:
            section_label("Risk score distribution")
            legit  = dfS.loc[dfS["isFraud"] == 0, "risk_score"].values
            fraud  = dfS.loc[dfS["isFraud"] == 1, "risk_score"].values

            t_low_val  = gaN["best_t_low"]  if gaN else 0.30
            t_high_val = gaN["best_t_high"] if gaN else 0.70

            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=legit, histnorm="probability density",
                name="Legitimate", nbinsx=50,
                marker_color=INFO, opacity=0.55,
            ))
            fig.add_trace(go.Histogram(
                x=fraud, histnorm="probability density",
                name="Fraud", nbinsx=50,
                marker_color=DANGER, opacity=0.65,
            ))
            fig.add_vline(x=t_low_val,  line_dash="dot",
                          line_color=WARN, line_width=1.5)
            fig.add_vline(x=t_high_val, line_dash="dot",
                          line_color=ACCENT, line_width=1.5)
            fig.add_vrect(x0=0, x1=t_low_val,
                          fillcolor=INFO, opacity=0.04, line_width=0)
            fig.add_vrect(x0=t_low_val, x1=t_high_val,
                          fillcolor=WARN, opacity=0.04, line_width=0)
            fig.add_vrect(x0=t_high_val, x1=1,
                          fillcolor=DANGER, opacity=0.04, line_width=0)
            fig.update_layout(
                **PLOTLY_LAYOUT, barmode="overlay", height=340,
                xaxis_title="Risk score", yaxis_title="Density",
            )
            fig.update_layout(legend=dict(
                orientation="h", yanchor="bottom", y=1.02,
                xanchor="right", x=1,
                bgcolor="rgba(14,16,20,0.85)",
                bordercolor=BORDER, borderwidth=1,
            ))
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

        with c2:
            section_label("Cost breakdown")
            if cr:
                cb     = cr["cost_breakdown"]
                labels = ["Missed fraud", "Review cost", "Customer friction"]
                values = [abs(cb["missed_fraud_loss"]),
                          abs(cb["review_cost"]),
                          abs(cb["friction_cost"])]
                colors = [DANGER, WARN, INFO]

                fig_pie = go.Figure(go.Pie(
                    labels=labels, values=values, hole=0.68,
                    marker=dict(colors=colors,
                                line=dict(color=BG_RAISED, width=3)),
                    textinfo="percent",
                    textfont=dict(size=11,
                                  family="'JetBrains Mono', monospace",
                                  color=TEXT),
                    sort=False,
                ))
                total_abs = sum(values)
                fig_pie.add_annotation(
                    text=f"<b>{fmt_cost(-total_abs)}</b><br>"
                         f"<span style='font-size:9px;color:{TEXT_MUTED}'>"
                         f"TOTAL LOSS</span>",
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(size=15, color=TEXT,
                              family="'Inter', sans-serif"),
                )
                fig_pie.update_layout(
                    **PLOTLY_LAYOUT, height=340, showlegend=True,
                )
                fig_pie.update_layout(legend=dict(
                    orientation="h", yanchor="bottom", y=-0.1,
                    xanchor="center", x=0.5,
                    bgcolor="rgba(0,0,0,0)",
                    bordercolor="rgba(0,0,0,0)",
                    font=dict(size=10, color=TEXT_MUTED),
                ))
                st.plotly_chart(fig_pie, use_container_width=True,
                                config={"displayModeBar": False})

        st.markdown("<br>", unsafe_allow_html=True)
        section_label("Recent decisions")
        if cr and "decisions_df" in cr:
            d = cr["decisions_df"].tail(12).reset_index(drop=True)
            display = pd.DataFrame({
                "Amount":   d["amount"].map(lambda x: f"${x:,.0f}"),
                "Risk":     d["risk_score"].map(lambda x: f"{x:.3f}"),
                "Actual":   d["actual"].map(
                    lambda x: "● Fraud" if x == 1 else "○ Legit"),
                "Decision": d["action"],
                "Cost":     d["cost"].map(
                    lambda x: f"${x:,.0f}" if x != 0 else "—"),
            })
            st.dataframe(display, use_container_width=True,
                         hide_index=True, height=360)


# ============= TAB 2: SIMULATOR =============
with tab_sim:
    if dfS is None:
        empty_state("Run the simulation to see transaction data")
    else:
        df_raw = st.session_state.df
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(kpi_card(
                "Transactions",
                animated_number(len(df_raw)),
            ), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi_card(
                "Fraud Rate",
                animated_number(df_raw["isFraud"].mean()*100,
                                decimals=2, suffix="%"),
            ), unsafe_allow_html=True)
        with c3:
            st.markdown(kpi_card(
                "Total Volume",
                animated_number(df_raw["amount"].sum(),
                                decimals=0, prefix="$"),
            ), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            section_label("Transaction types")
            counts = df_raw["transactionType"].value_counts()
            fig = go.Figure(go.Bar(
                y=counts.index[::-1], x=counts.values[::-1],
                orientation="h",
                marker=dict(color=ACCENT, line=dict(color=BG_RAISED, width=0)),
                text=counts.values[::-1], textposition="outside",
                textfont=dict(color=TEXT_MUTED, size=10,
                              family="'JetBrains Mono', monospace"),
            ))
            fig.update_layout(**PLOTLY_LAYOUT, height=300, showlegend=False)
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

        with c2:
            section_label("Amounts by fraud label")
            fig = go.Figure()

            # Convert our hex tokens to rgba() so Plotly's Box.fillcolor
            # validator accepts them (it rejects 8-char hex).
            def _hex_to_rgba(hx: str, alpha: float = 0.13) -> str:
                hx = hx.lstrip("#")
                r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
                return f"rgba({r},{g},{b},{alpha})"

            for label, color, name in [(0, INFO, "Legit"),
                                       (1, DANGER, "Fraud")]:
                sub = df_raw[df_raw["isFraud"] == label]["amount"]
                fig.add_trace(go.Box(
                    y=sub, name=name,
                    marker_color=color,
                    line=dict(color=color),
                    fillcolor=_hex_to_rgba(color, 0.13),
                    boxmean=True,
                ))
            fig.update_layout(
                **PLOTLY_LAYOUT, height=300, yaxis_type="log",
                yaxis_title="Amount (log)",
            )
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})


# ============= TAB 3: AUTOML =============
with tab_automl:
    if rep is None:
        empty_state("Run the simulation to see AutoML results")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(kpi_card(
                "Best Model",
                f'<p class="kpi-value" style="font-size:1.15rem;">'
                f'{html.escape(rep["best_model"])}</p>',
            ), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi_card(
                "Test AUC",
                animated_number(rep["test_auc"]*100, decimals=2, suffix="%"),
            ), unsafe_allow_html=True)
        with c3:
            cm = rep["confusion_matrix"]
            tp = int(cm[1, 1]); fn = int(cm[1, 0])
            rec = 100 * tp / max(tp + fn, 1)
            st.markdown(kpi_card(
                "Fraud Recall",
                animated_number(rec, decimals=1, suffix="%"),
            ), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="large")

        with c1:
            section_label("Model comparison (cross-val AUC)")
            scores = rep["scores"]
            names  = list(scores.keys())
            aucs   = [scores[n] for n in names]
            best   = rep["best_model"]
            colors = [ACCENT if n == best else BORDER for n in names]
            fig = go.Figure(go.Bar(
                x=aucs, y=names, orientation="h",
                marker=dict(color=colors),
                text=[f"{a:.4f}" for a in aucs],
                textposition="outside",
                textfont=dict(color=TEXT_MUTED, size=10,
                              family="'JetBrains Mono', monospace"),
            ))
            fig.update_layout(
                **PLOTLY_LAYOUT, height=300, showlegend=False,
            )
            fig.update_xaxes(range=[min(aucs)*0.95, 1.0])
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

        with c2:
            section_label("Confusion matrix")
            cm = rep["confusion_matrix"]
            z = [[int(cm[1,1]), int(cm[1,0])],
                 [int(cm[0,1]), int(cm[0,0])]]
            fig = go.Figure(go.Heatmap(
                z=z,
                x=["Predicted Fraud", "Predicted Legit"],
                y=["Actual Fraud", "Actual Legit"],
                colorscale=[[0, BG_RAISED], [0.5, ACCENT_SOFT], [1, ACCENT]],
                showscale=False,
                text=[[f"{v:,}" for v in row] for row in z],
                texttemplate="%{text}",
                textfont=dict(size=16, color=TEXT,
                              family="'JetBrains Mono', monospace"),
            ))
            fig.update_layout(**PLOTLY_LAYOUT, height=300)
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})


# ============= TAB 4: POLICY (GA) =============
with tab_ga:
    if not gaN:
        empty_state("Run the policy optimizer to see GA convergence")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(kpi_card(
                "Optimal T_low",
                animated_number(gaN["best_t_low"], decimals=3),
            ), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi_card(
                "Optimal T_high",
                animated_number(gaN["best_t_high"], decimals=3),
            ), unsafe_allow_html=True)
        with c3:
            best_cost = abs(gaN["best_cost_per_gen"][-1])
            st.markdown(kpi_card(
                "Evolved Loss",
                animated_number(best_cost, decimals=0, prefix="$"),
            ), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        section_label("Convergence over generations")
        costs = [abs(c) for c in gaN["best_cost_per_gen"]]
        gens  = list(range(1, len(costs) + 1))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=gens, y=costs, mode="lines",
            line=dict(color=ACCENT, width=2.5, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(124,92,255,0.08)",
            name="Best cost",
        ))
        min_idx = int(np.argmin(costs))
        fig.add_trace(go.Scatter(
            x=[gens[min_idx]], y=[costs[min_idx]],
            mode="markers",
            marker=dict(color=ACCENT, size=12, symbol="diamond",
                        line=dict(color=TEXT, width=1)),
            name=f"Optimal (gen {gens[min_idx]})",
        ))
        fig.update_layout(
            **PLOTLY_LAYOUT, height=380,
            xaxis_title="Generation", yaxis_title="Total loss",
        )
        fig.update_layout(legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            bgcolor="rgba(14,16,20,0.85)",
            bordercolor=BORDER, borderwidth=1,
        ))
        st.plotly_chart(fig, use_container_width=True,
                        config={"displayModeBar": False})


# ============= TAB 5: GAN ATTACK (Before / After) =============
with tab_gan:
    if not st.session_state.gan_attacked:
        empty_state(
            "Run the full pipeline (simulate → optimise → attack) "
            "to unlock the comparison view", 380)
    else:
        cost_pre  = st.session_state.cost_pre_gan
        cost_post = st.session_state.cost_result
        df_post   = st.session_state.df_scored

        stealth_mask    = df_post["initiator"].str.startswith("STEALTH", na=False)
        stealth_scores  = df_post.loc[stealth_mask, "risk_score"].values
        regular_fraud_m = (df_post["isFraud"] == 1) & (~stealth_mask)
        regular_scores  = df_post.loc[regular_fraud_m, "risk_score"].values

        t_low_val  = gaN["best_t_low"]
        t_high_val = gaN["best_t_high"]

        # Headline impact banner
        pre_loss  = abs(cost_pre["total_cost"])
        post_loss = abs(cost_post["total_cost"])
        delta_pct = 100 * (post_loss - pre_loss) / max(pre_loss, 1)
        evasion   = (stealth_scores < t_low_val).mean() * 100

        st.markdown(
            f'<div class="card-glow">'
            f'  <p class="eyebrow" style="color:{DANGER};">⚠ ADVERSARIAL ATTACK ACTIVE</p>'
            f'  <p class="h2">The GAN has evaded the guard on '
            f'    <span style="color:{DANGER};">{evasion:.0f}%</span> of stealth samples, '
            f'    increasing total loss by '
            f'    <span style="color:{DANGER};">{delta_pct:+.0f}%</span>.</p>'
            f'  <p class="subtle">Compare the system state before and after the attack below.</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

        # ── BEFORE / AFTER SIDE BY SIDE ──
        left, right = st.columns(2, gap="large")

        def render_side(container, title, eyebrow_color, cost_result):
            with container:
                st.markdown(
                    f'<p class="eyebrow" style="color:{eyebrow_color};">{title}</p>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="card">'
                    f'  <p class="kpi-label">Total loss</p>'
                    f'  <p class="kpi-value">{fmt_cost(-abs(cost_result["total_cost"]))}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # Action breakdown mini-bars
                ac = cost_result["action_counts"]
                total = sum(ac.values()) or 1
                pct = {k: 100*v/total for k, v in ac.items()}
                st.markdown(
                    f'<div class="card" style="margin-top:0.8rem;">'
                    f'  <p class="kpi-label">Decision mix</p>'
                    f'  <div style="display:flex;height:8px;border-radius:4px;'
                    f'   overflow:hidden;margin-top:0.5rem;">'
                    f'    <div style="width:{pct["APPROVE"]:.1f}%;background:{SUCCESS};"></div>'
                    f'    <div style="width:{pct["REVIEW"]:.1f}%;background:{WARN};"></div>'
                    f'    <div style="width:{pct["BLOCK"]:.1f}%;background:{DANGER};"></div>'
                    f'  </div>'
                    f'  <div style="display:flex;justify-content:space-between;'
                    f'   margin-top:0.8rem;font-family:\'JetBrains Mono\',monospace;'
                    f'   font-size:0.72rem;color:{TEXT_MUTED};">'
                    f'    <span><span style="color:{SUCCESS};">●</span> APPROVE {ac["APPROVE"]:,}</span>'
                    f'    <span><span style="color:{WARN};">●</span> REVIEW {ac["REVIEW"]:,}</span>'
                    f'    <span><span style="color:{DANGER};">●</span> BLOCK {ac["BLOCK"]:,}</span>'
                    f'  </div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        render_side(left,  "BEFORE ATTACK", SUCCESS, cost_pre)
        render_side(right, "AFTER ATTACK",  DANGER,  cost_post)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Risk score distributions (stealth vs regular) ──
        section_label("Stealth fraud vs regular fraud — risk score")
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=regular_scores, histnorm="probability density",
            name="Regular fraud", marker_color=DANGER,
            opacity=0.55, nbinsx=40,
        ))
        fig.add_trace(go.Histogram(
            x=stealth_scores, histnorm="probability density",
            name="Stealth fraud (GAN)", marker_color=WARN,
            opacity=0.75, nbinsx=40,
        ))
        fig.add_vline(x=t_low_val, line_dash="dot",
                      line_color=ACCENT, line_width=1.5,
                      annotation_text=f"T_low={t_low_val:.2f}",
                      annotation_font_color=TEXT_MUTED,
                      annotation_font_size=10)
        fig.update_layout(
            **PLOTLY_LAYOUT, barmode="overlay", height=320,
            xaxis_title="Risk score", yaxis_title="Density",
        )
        fig.update_layout(legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            bgcolor="rgba(14,16,20,0.85)",
            bordercolor=BORDER, borderwidth=1,
        ))
        st.plotly_chart(fig, use_container_width=True,
                        config={"displayModeBar": False})

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Evasion breakdown ──
        section_label("What happened to the stealth fraud")
        evaded    = int((stealth_scores < t_low_val).sum())
        grey      = int(((stealth_scores >= t_low_val) &
                         (stealth_scores < t_high_val)).sum())
        caught    = int((stealth_scores >= t_high_val).sum())
        total_s   = len(stealth_scores)

        fig = go.Figure(go.Bar(
            x=["Evaded (APPROVE)", "Grey zone (REVIEW)", "Caught (BLOCK)"],
            y=[evaded, grey, caught],
            marker_color=[SUCCESS, WARN, DANGER],
            text=[f"{v}<br>{100*v/max(total_s,1):.0f}%"
                  for v in [evaded, grey, caught]],
            textposition="outside",
            textfont=dict(color=TEXT, size=11,
                          family="'JetBrains Mono', monospace"),
        ))
        fig.update_layout(
            **PLOTLY_LAYOUT, height=300, showlegend=False,
            yaxis_title="Stealth transactions",
        )
        st.plotly_chart(fig, use_container_width=True,
                        config={"displayModeBar": False})



# FOOTER

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    f'<p style="text-align:center;font-family:\'JetBrains Mono\',monospace;'
    f'font-size:0.62rem;color:{TEXT_DIM};letter-spacing:0.12em;">'
    f'FRAUDSENTINEL · MoMTSim (Azamuke et al., 2025) · '
    f'SIMULATE → SCORE → OPTIMISE → ATTACK</p>',
    unsafe_allow_html=True,
)