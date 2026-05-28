"""Dubai Off-Plan Property Risk Scoring — interactive POC.

Run with:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from dubai_risk.corpus import DEVELOPER_TIERS, DUBAI_COMMUNITIES, generate_corpus
from dubai_risk.llm import AnthropicClient, LLMConfig, is_api_key_set
from dubai_risk.orchestrator import Orchestrator, OrchestratorConfig
from dubai_risk.schema import UnifiedNarrative


CORPUS_PATH = HERE.parent / "data" / "corpus.csv"
SECTIONS = [
    "Project Snapshot",
    "Developer Track Record",
    "Escrow and Construction Progress",
    "Market Environment",
    "Bottom Line",
]
AGENT_NAMES = {
    "DHA": "Developer History",
    "ESA": "Escrow Status",
    "MSA": "Market Signals",
    "NSA": "Narrative Synthesis",
}
AGENT_WEIGHTS = {"DHA": 0.40, "ESA": 0.40, "MSA": 0.20}
AGENT_COLORS = {
    "DHA": "#2563eb",  # blue
    "ESA": "#0891b2",  # cyan
    "MSA": "#7c3aed",  # violet
}


# --------------------------------------------------------------------------- #
# Theme + page setup                                                          #
# --------------------------------------------------------------------------- #

def _apply_theme():
    st.set_page_config(
        page_title="Dubai Off-Plan Risk · POC",
        page_icon="🏙️",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "About": (
                "Reference implementation of Multi-Agent Generative-AI for "
                "Off-Plan Property Risk Scoring in Dubai. POC build."
            ),
        },
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stApp, button, input, textarea, select {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        .stApp {
            background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
        }

        /* Hide Streamlit branding for POC look */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {
            background: transparent;
            height: 0;
        }
        .stDeployButton {display: none;}

        /* Brand bar */
        .brand-bar {
            background: linear-gradient(135deg, #0f2c5f 0%, #1e3a8a 50%, #0891b2 100%);
            color: white;
            padding: 1.5rem 2rem;
            margin: -3rem -1rem 1.5rem -1rem;
            border-radius: 0 0 16px 16px;
            box-shadow: 0 4px 24px rgba(15, 44, 95, 0.15);
        }
        .brand-bar h1 {
            margin: 0 !important;
            color: white !important;
            font-size: 1.6rem !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em;
        }
        .brand-bar .subtitle {
            color: rgba(255,255,255,0.85);
            font-size: 0.92rem;
            margin-top: 0.25rem;
            font-weight: 400;
        }
        .brand-bar .meta {
            display: inline-flex;
            gap: 0.75rem;
            margin-top: 0.6rem;
            font-size: 0.78rem;
            color: rgba(255,255,255,0.95);
        }
        .brand-bar .pill {
            background: rgba(255,255,255,0.18);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            backdrop-filter: blur(4px);
            border: 1px solid rgba(255,255,255,0.25);
            font-weight: 500;
        }
        .brand-bar .pill .dot {
            display: inline-block;
            width: 6px;
            height: 6px;
            background: #10b981;
            border-radius: 50%;
            margin-right: 0.35rem;
            box-shadow: 0 0 8px #10b981;
            vertical-align: middle;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
        section[data-testid="stSidebar"] .stMarkdown h3 {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #64748b;
            font-weight: 700;
            margin: 1.25rem 0 0.5rem 0;
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 0.4rem;
        }

        /* KPI cards */
        .kpi-card {
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.7rem;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 600;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.7rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.1;
            letter-spacing: -0.02em;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748b;
            margin-top: 0.2rem;
        }

        /* Specialist agent cards */
        .agent-card {
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.2rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .agent-card-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 0.75rem;
        }
        .agent-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 6px;
            font-size: 0.68rem;
            font-weight: 700;
            color: white;
            letter-spacing: 0.04em;
        }
        .agent-name {
            font-size: 1rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 0.3rem;
        }
        .agent-weight {
            font-size: 0.72rem;
            color: #64748b;
            font-weight: 500;
        }
        .agent-score {
            font-size: 2.2rem;
            font-weight: 800;
            line-height: 1;
            letter-spacing: -0.03em;
            margin: 0.5rem 0 0.2rem 0;
        }
        .agent-ci {
            font-size: 0.78rem;
            color: #64748b;
            margin-bottom: 0.75rem;
        }
        .contrib-bar {
            background: #f1f5f9;
            height: 6px;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.5rem 0 0.4rem 0;
        }
        .contrib-fill {
            height: 100%;
            border-radius: 999px;
        }
        .contrib-text {
            font-size: 0.72rem;
            color: #475569;
            font-weight: 500;
        }
        .rationale {
            font-size: 0.86rem;
            color: #334155;
            line-height: 1.5;
            margin-top: 0.5rem;
            padding-top: 0.75rem;
            border-top: 1px solid #f1f5f9;
        }

        /* Section title */
        .section-title {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #64748b;
            font-weight: 700;
            margin: 1.75rem 0 0.75rem 0;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .section-title::after {
            content: "";
            flex: 1;
            height: 1px;
            background: #e2e8f0;
        }

        /* Citation chips */
        .cite-chip {
            display: inline-block;
            background: #eff6ff;
            color: #1e40af;
            padding: 0.05rem 0.4rem;
            border-radius: 4px;
            font-size: 0.7rem;
            font-weight: 600;
            margin: 0 0.15rem;
            border: 1px solid #dbeafe;
            vertical-align: super;
            line-height: 1.2;
        }

        /* Narrative sentences */
        .nsent {
            background: white;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            border: 1px solid #e2e8f0;
            border-left: 3px solid #2563eb;
            margin-bottom: 0.6rem;
            font-size: 0.93rem;
            line-height: 1.55;
            color: #1e293b;
        }

        /* Footnote panel */
        .footnote-panel {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem 1.2rem;
        }
        .footnote {
            font-size: 0.78rem;
            color: #475569;
            margin-bottom: 0.45rem;
            line-height: 1.4;
        }
        .footnote .num {
            display: inline-block;
            background: #1e40af;
            color: white;
            font-weight: 700;
            font-size: 0.65rem;
            min-width: 18px;
            height: 18px;
            text-align: center;
            border-radius: 4px;
            margin-right: 0.4rem;
            padding: 0 0.25rem;
        }
        .footnote code {
            background: #e0e7ff;
            color: #1e3a8a;
            padding: 0.05rem 0.3rem;
            border-radius: 3px;
            font-size: 0.7rem;
        }

        /* Risk band pill */
        .band-pill {
            display: inline-block;
            padding: 0.3rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.78rem;
            letter-spacing: 0.02em;
        }

        /* Buttons */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #1e40af 0%, #0891b2 100%) !important;
            border: none !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em !important;
            box-shadow: 0 4px 12px rgba(30, 64, 175, 0.25) !important;
            transition: all 0.2s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(30, 64, 175, 0.35) !important;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0;
            border-bottom: 1px solid #e2e8f0;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.6rem 1.2rem;
            font-weight: 500;
            color: #64748b;
        }
        .stTabs [aria-selected="true"] {
            color: #1e40af !important;
            font-weight: 700 !important;
        }

        /* Footer */
        .app-footer {
            text-align: center;
            color: #94a3b8;
            font-size: 0.75rem;
            margin-top: 3rem;
            padding: 1.5rem 0;
            border-top: 1px solid #e2e8f0;
        }

        h1, h2, h3, h4 {
            color: #0f172a !important;
            letter-spacing: -0.015em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _band(r: float) -> tuple[str, str, str]:
    """Return (label, hex_color, bg_color)."""
    if r < 25:
        return "Low risk", "#10b981", "#d1fae5"
    if r < 50:
        return "Moderate risk", "#f59e0b", "#fef3c7"
    if r < 75:
        return "Elevated risk", "#f97316", "#ffedd5"
    return "High risk", "#ef4444", "#fee2e2"


# --------------------------------------------------------------------------- #
# Charts                                                                      #
# --------------------------------------------------------------------------- #

def _gauge(score: float, lo: float, hi: float) -> go.Figure:
    _, color, _ = _band(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"font": {"size": 44, "color": color, "family": "Inter"},
                "suffix": "<span style='font-size:0.55em;color:#94a3b8;'> / 100</span>"},
        gauge={
            "shape": "angular",
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#cbd5e1",
                     "tickfont": {"size": 10, "color": "#94a3b8"},
                     "tickvals": [0, 25, 50, 75, 100]},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 25], "color": "#d1fae5"},
                {"range": [25, 50], "color": "#fef3c7"},
                {"range": [50, 75], "color": "#ffedd5"},
                {"range": [75, 100], "color": "#fee2e2"},
            ],
        },
        domain={"x": [0, 1], "y": [0.05, 1]},
    ))
    fig.update_layout(
        margin=dict(l=20, r=20, t=20, b=10),
        height=240,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter"},
    )
    return fig


def _radar(narr: UnifiedNarrative) -> go.Figure:
    by_agent = {p.agent: p for p in narr.partials}
    agents = ["DHA", "ESA", "MSA"]
    risks = [by_agent[a].partial_risk for a in agents]
    # Close the loop
    cats = [AGENT_NAMES[a] for a in agents] + [AGENT_NAMES[agents[0]]]
    vals = risks + [risks[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals, theta=cats, fill="toself",
        fillcolor="rgba(30, 64, 175, 0.15)",
        line=dict(color="#1e40af", width=2),
        marker=dict(color="#1e40af", size=8),
        name="Sub-scores",
        hovertemplate="<b>%{theta}</b><br>%{r:.1f} / 100<extra></extra>",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(range=[0, 100], showticklabels=True,
                            tickfont={"size": 9, "color": "#94a3b8"},
                            gridcolor="#e2e8f0"),
            angularaxis=dict(tickfont={"size": 11, "color": "#475569",
                                      "family": "Inter"},
                             gridcolor="#e2e8f0"),
            bgcolor="rgba(0,0,0,0)",
        ),
        showlegend=False,
        margin=dict(l=50, r=50, t=20, b=20),
        height=260,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter"},
    )
    return fig


def _signals_chart_per_agent(agent_partial) -> go.Figure:
    """One mini horizontal bar chart for a single agent's signals.

    Each agent's signals are on different scales (ratios, counts, percentiles),
    so a single shared-axis chart was unreadable. Per-agent sub-plots let each
    scale fit its own range.
    """
    if not agent_partial.signals:
        return go.Figure()
    sigs = list(agent_partial.signals)
    names = [s.name.replace("_", " ") for s in sigs]
    values = [s.value for s in sigs]
    color = AGENT_COLORS[agent_partial.agent]
    fig = go.Figure(go.Bar(
        y=names, x=values,
        orientation="h",
        marker=dict(color=color),
        text=[f"{v:.3g}" for v in values],
        textposition="outside",
        textfont={"size": 10, "color": "#475569"},
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x:.4g}<extra></extra>",
    ))
    max_v = max(values) if values else 1.0
    fig.update_layout(
        height=max(180, 32 * len(sigs) + 60),
        margin=dict(l=10, r=60, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter", "size": 11, "color": "#334155"},
        showlegend=False,
        xaxis=dict(gridcolor="#f1f5f9", title="",
                   range=[0, max_v * 1.25] if max_v > 0 else None),
        yaxis=dict(automargin=True, title="",
                   tickfont={"size": 11}),
        bargap=0.35,
    )
    return fig


# --------------------------------------------------------------------------- #
# Inputs                                                                      #
# --------------------------------------------------------------------------- #

@st.cache_data
def _load_corpus() -> pd.DataFrame:
    if CORPUS_PATH.exists():
        return pd.read_csv(CORPUS_PATH)
    return generate_corpus(n=50, seed=42)


def _row_from_form() -> pd.Series:
    st.markdown("**Identity**")
    c1, c2 = st.columns(2)
    project = c1.text_input("Project ID", "PRJ-CUSTOM-001")
    community = c2.selectbox(
        "Community", DUBAI_COMMUNITIES, index=1
    )

    st.markdown("**Developer (DLD registry)**")
    c1, c2 = st.columns(2)
    tier_options = [t[0] for t in DEVELOPER_TIERS]
    dev_tier = c1.selectbox("Developer tier", tier_options, index=1)
    otd = c2.slider(
        "On-time-delivery ratio", 0.0, 1.0, 0.85, 0.01,
        help="Fraction of past projects delivered by the advertised date.",
    )
    c1, c2 = st.columns(2)
    n_proj = c1.number_input("Completed projects", 1, 200, 15)
    cancel = c2.slider("RERA cancellation rate", 0.0, 0.5, 0.03, 0.005)

    st.markdown("**Escrow + construction (Law 8/2007)**")
    c1, c2 = st.columns(2)
    completion = c1.slider("Construction completion", 0.0, 1.0, 0.55, 0.01)
    slope = c2.slider("Construction slope (%/mo)", 0.0, 5.0, 1.8, 0.05)
    c1, c2 = st.columns(2)
    slope_sd = c1.slider("Slope variance (sd)", 0.0, 2.0, 0.30, 0.01)
    disb_coll = c2.slider("Disb/coll ratio (12m)", 0.0, 1.0, 0.58, 0.01)
    milestone_cov = st.slider(
        "Milestone coverage", 0.0, 1.0, 0.97, 0.01,
        help="Share of disbursements gated on a certified milestone.",
    )

    st.markdown("**Market (DLD Open Data Portal)**")
    c1, c2 = st.columns(2)
    psf_pct = c1.slider("Price/sqft percentile", 1.0, 99.0, 55.0, 1.0)
    absorption = c2.slider("90-day absorption rate", 0.0, 1.0, 0.30, 0.01)
    c1, c2 = st.columns(2)
    yield_pct = c1.slider("Rental yield % (gross)", 1.0, 12.0, 6.2, 0.1)
    pipeline = c2.number_input(
        "Supply pipeline (12m)", 0, 10000, 1200
    )

    return pd.Series({
        "Project": project,
        "Master Project": community,
        "developer_tier": dev_tier,
        "developer_on_time_delivery_ratio": otd,
        "developer_n_projects": int(n_proj),
        "developer_cancellation_rate": cancel,
        "escrow_construction_completion": completion,
        "escrow_construction_slope_pct_per_month": slope,
        "escrow_construction_slope_sd": slope_sd,
        "escrow_disbursement_to_collection": disb_coll,
        "escrow_milestone_coverage": milestone_cov,
        "market_price_psf_percentile": psf_pct,
        "market_absorption_rate_90d": absorption,
        "market_rental_yield_pct": yield_pct,
        "market_supply_pipeline_units": int(pipeline),
        "expert_risk_label": 0,
    })


# --------------------------------------------------------------------------- #
# Rendering                                                                   #
# --------------------------------------------------------------------------- #

def _render_brand_bar(used_real: bool | None):
    engine = "Claude Sonnet 4.5" if used_real else (
        "Deterministic fallback" if used_real is False else "—"
    )
    st.markdown(
        f"""
        <div class="brand-bar">
            <h1>🏙️ Dubai Off-Plan Risk Intelligence</h1>
            <div class="subtitle">
                Multi-Agent Generative AI · Citation-grounded property risk scoring
            </div>
            <div class="meta">
                <span class="pill"><span class="dot"></span>POC · v0.1</span>
                <span class="pill">Engine: {engine}</span>
                <span class="pill">DLD · RERA · Law 8/2007 schema</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _kpi(label: str, value: str, sub: str = ""):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _section_title(text: str):
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def _build_citation_index(narr: UnifiedNarrative) -> dict[str, int]:
    """Stable ordering: walk every citation in narrative order, assign 1..N."""
    idx: dict[str, int] = {}
    n = 0
    for s in narr.sentences:
        for c in s.citations:
            key = f"{c.agent}|{c.source_uri}"
            if key not in idx:
                n += 1
                idx[key] = n
    return idx


def _render_kpi_strip(narr: UnifiedNarrative, dt: float, used_real: bool):
    label, color, _ = _band(narr.unified_risk)
    n_sent = len(narr.sentences)
    n_cited = sum(1 for s in narr.sentences if s.citations)
    pct_cited = n_cited / max(1, n_sent)
    width = narr.risk_ci_high - narr.risk_ci_low

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Unified Risk</div>
                <div class="kpi-value" style="color:{color};">
                    {narr.unified_risk:.1f}<span style="color:#94a3b8;font-size:0.55em;font-weight:500;"> / 100</span>
                </div>
                <div class="kpi-sub">
                    <span class="band-pill" style="background:{color}1a;color:{color};">
                        {label}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        _kpi(
            "95% Confidence Interval",
            f"[{narr.risk_ci_low:.1f}, {narr.risk_ci_high:.1f}]",
            f"Width {width:.1f} points",
        )
    with c3:
        cite_color = "#10b981" if pct_cited >= 1.0 else "#f59e0b"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Citation Compliance</div>
                <div class="kpi-value" style="color:{cite_color};">
                    {pct_cited:.0%}
                </div>
                <div class="kpi-sub">{n_cited} / {n_sent} sentences cited</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        eng = "Claude Sonnet 4.5" if used_real else "Deterministic"
        _kpi("Latency", f"{dt:.1f}s", eng)


def _render_specialists(narr: UnifiedNarrative):
    _section_title("Specialist agents · weighted reconciliation")
    cols = st.columns(3)
    for col, p in zip(cols, narr.partials):
        with col:
            label, color, _ = _band(p.partial_risk)
            weight = AGENT_WEIGHTS[p.agent]
            contribution = p.partial_risk * weight
            agent_color = AGENT_COLORS[p.agent]
            st.markdown(
                f"""
                <div class="agent-card">
                    <div class="agent-card-header">
                        <div>
                            <span class="agent-badge"
                                  style="background:{agent_color};">{p.agent}</span>
                            <div class="agent-name">{AGENT_NAMES[p.agent]}</div>
                        </div>
                        <div class="agent-weight">w = {weight:.2f}</div>
                    </div>
                    <div class="agent-score" style="color:{color};">
                        {p.partial_risk:.1f}<span style="color:#94a3b8;font-size:0.45em;font-weight:500;"> / 100</span>
                    </div>
                    <div class="agent-ci">
                        CI [{p.risk_ci_low:.1f}, {p.risk_ci_high:.1f}]
                    </div>
                    <div class="contrib-text">
                        Contribution to unified score: <b style="color:{agent_color};">
                        {contribution:.1f}</b> pts
                    </div>
                    <div class="contrib-bar">
                        <div class="contrib-fill"
                             style="background:{agent_color};width:{contribution}%;"></div>
                    </div>
                    <div class="rationale">{p.rationale}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander(
                f"Evidence · {len(p.signals)} signals · {len(p.facts)} facts"
            ):
                if p.signals:
                    st.markdown("**Signals**")
                    sig_df = pd.DataFrame([
                        {"signal": s.name,
                         "value": f"{s.value:.4g}",
                         "unit": s.unit or "—"}
                        for s in p.signals
                    ])
                    st.dataframe(sig_df, hide_index=True,
                                 use_container_width=True)
                st.markdown("**Facts**")
                for fact in p.facts:
                    st.markdown(f"- {fact.statement}")


def _render_narrative(narr: UnifiedNarrative, cite_idx: dict[str, int]):
    _section_title("Unified narrative · cited reasoning")
    tabs = st.tabs(SECTIONS)
    for tab, section in zip(tabs, SECTIONS):
        with tab:
            sents = [s for s in narr.sentences if s.section == section]
            if not sents:
                st.caption("No sentences emitted for this section.")
                continue
            for s in sents:
                chips = "".join(
                    f'<span class="cite-chip">'
                    f'{cite_idx[f"{c.agent}|{c.source_uri}"]}</span>'
                    for c in s.citations
                )
                st.markdown(
                    f'<div class="nsent">{s.text} {chips}</div>',
                    unsafe_allow_html=True,
                )


def _render_footnotes(narr: UnifiedNarrative, cite_idx: dict[str, int]):
    _section_title("Sources · cited evidence")
    # Build reverse lookup: idx -> (agent, uri, snippet)
    seen: dict[int, tuple[str, str, str | None]] = {}
    for s in narr.sentences:
        for c in s.citations:
            n = cite_idx[f"{c.agent}|{c.source_uri}"]
            if n not in seen:
                seen[n] = (c.agent, c.source_uri, c.snippet)
    rows = "".join(
        f'<div class="footnote">'
        f'<span class="num">{n}</span>'
        f'<b>[{agent}]</b> <code>{uri}</code>'
        + (f' — {snippet}' if snippet else '')
        + '</div>'
        for n, (agent, uri, snippet) in sorted(seen.items())
    )
    st.markdown(
        f'<div class="footnote-panel">{rows}</div>',
        unsafe_allow_html=True,
    )


def _render_methodology():
    with st.expander("Methodology · how this score is computed"):
        st.markdown(
            """
**Architecture.** Three domain-specialist agents — **Developer History (DHA)**,
**Escrow Status (ESA)**, **Market Signals (MSA)** — run in parallel against
their respective evidence stores (DLD developer registry, RERA escrow / Law
8/2007 milestone records, DLD Open Data Portal Transactions). Each emits a
**partial assessment** with facts, numeric signals, a sub-score on the 0–100
risk scale, and a confidence interval.

A fourth **Narrative Synthesis Agent (NSA)** reconciles the three partial
assessments into the unified score using calibrated weights
**w_DHA = 0.40, w_ESA = 0.40, w_MSA = 0.20**, with a delta-method approximation
for propagating confidence intervals.

**Citation invariant.** Every sentence in the unified narrative is required
to carry at least one citation that resolves to a fact emitted by one of the
specialist agents. An auditor (`UnifiedNarrative.assert_cited`) verifies this
before any output is released. The synthesis agent runs Reflexion-style
retries (up to 3 attempts) if the auditor rejects its output.

**Engines.** With `ANTHROPIC_API_KEY` set the four agents call **Claude
Sonnet 4.5** with deterministic prompts. Without a key, a deterministic
structured-fallback path runs the same schema using closed-form scoring —
useful for offline evaluation and CI.

**Provenance.** The corpus is a schema-conformant simulator calibrated against
published DLD aggregates. Real-data ingestion against the live DLD Open Data
Portal is intentionally out of scope of this POC.
            """
        )


def _narrative_to_markdown(
    narr: UnifiedNarrative, dt: float, used_real: bool,
    cite_idx: dict[str, int],
) -> str:
    label, _, _ = _band(narr.unified_risk)
    lines = [
        f"# Risk assessment · {narr.project_id}",
        "",
        f"**Unified risk score:** {narr.unified_risk:.1f} / 100 ({label})  ",
        f"**95% CI:** [{narr.risk_ci_low:.1f}, {narr.risk_ci_high:.1f}]  ",
        f"**Engine:** {'Claude Sonnet 4.5' if used_real else 'Deterministic fallback'}  ",
        f"**Latency:** {dt:.1f}s  ",
        "",
    ]
    for section in SECTIONS:
        sents = [s for s in narr.sentences if s.section == section]
        if not sents:
            continue
        lines.append(f"## {section}")
        lines.append("")
        for s in sents:
            nums = ", ".join(
                str(cite_idx[f"{c.agent}|{c.source_uri}"]) for c in s.citations
            )
            lines.append(f"- {s.text} [{nums}]")
        lines.append("")
    lines.append("## Sources")
    lines.append("")
    seen = {}
    for s in narr.sentences:
        for c in s.citations:
            n = cite_idx[f"{c.agent}|{c.source_uri}"]
            if n not in seen:
                seen[n] = (c.agent, c.source_uri, c.snippet)
    for n in sorted(seen):
        agent, uri, snip = seen[n]
        snip_str = f" — {snip}" if snip else ""
        lines.append(f"{n}. **[{agent}]** `{uri}`{snip_str}")
    lines.append("")
    lines.append("## Specialist sub-scores")
    lines.append("")
    for p in narr.partials:
        w = AGENT_WEIGHTS[p.agent]
        contrib = p.partial_risk * w
        lines.append(
            f"- **{AGENT_NAMES[p.agent]} ({p.agent})** · "
            f"{p.partial_risk:.1f}/100 (CI [{p.risk_ci_low:.1f}, "
            f"{p.risk_ci_high:.1f}]) · weight {w:.2f} · "
            f"contribution {contrib:.1f}pt"
        )
        lines.append(f"  - {p.rationale}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Sidebar                                                                     #
# --------------------------------------------------------------------------- #

def _sidebar() -> tuple[pd.Series | None, str, bool, bool, bool]:
    """Returns (row, model, use_real, self_critique, score_clicked)."""
    with st.sidebar:
        st.markdown("### Project")
        mode = st.radio(
            "Source",
            ["Corpus sample", "Custom features"],
            index=0,
            label_visibility="collapsed",
            horizontal=True,
        )
        row = None
        if mode == "Corpus sample":
            corpus = _load_corpus()
            choice = st.selectbox(
                "Project",
                corpus["Project"].tolist(),
                help=f"{len(corpus)} simulated DLD-schema-conformant projects.",
            )
            row = corpus[corpus["Project"] == choice].iloc[0]
            st.markdown(
                f"""
                <div style="font-size:0.78rem;color:#475569;
                            background:#f8fafc;padding:0.6rem 0.75rem;
                            border-radius:8px;border:1px solid #e2e8f0;
                            margin-top:0.4rem;">
                  <div><b>Community:</b> {row['Master Project']}</div>
                  <div><b>Developer tier:</b> {row['developer_tier']}</div>
                  <div><b>Expert label:</b> {int(row['expert_risk_label'])} / 5</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            with st.expander("Project features", expanded=True):
                row = _row_from_form()

        st.markdown("### Engine")
        api_ok = is_api_key_set()
        use_real = st.toggle(
            "Use Claude Sonnet 4.5",
            value=api_ok,
            disabled=not api_ok,
            help=(
                "Requires ANTHROPIC_API_KEY. Off = deterministic structured "
                "fallback (same schema, same citations, no API spend)."
            ),
        )
        if not api_ok:
            st.caption("🔑 No API key — running in fallback mode.")
        model = st.text_input(
            "Model", "claude-sonnet-4-5", disabled=not use_real
        )
        self_critique = st.toggle(
            "Reflexion self-critique pass", value=False,
            help="Optional Reflexion-style re-validation of the narrative.",
        )

        st.markdown("### Actions")
        score = st.button("⚡ Score this project",
                          type="primary", use_container_width=True)

        st.markdown(
            """
            <div style="font-size:0.7rem;color:#94a3b8;
                        margin-top:2rem;text-align:center;
                        padding-top:1rem;border-top:1px solid #e2e8f0;">
                Reference implementation of the paper<br>
                <i>Multi-Agent Generative-AI for Off-Plan Property Risk
                Scoring in Dubai</i>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return row, model, use_real, self_critique, score


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def main():
    _apply_theme()
    row, model, use_real, self_critique, score_clicked = _sidebar()

    if "narr" in st.session_state:
        used_real = st.session_state["used_real"]
    else:
        used_real = None
    _render_brand_bar(used_real)

    if score_clicked:
        llm = AnthropicClient(LLMConfig(model=model)) if use_real else None
        orch = Orchestrator(
            llm=llm,
            config=OrchestratorConfig(use_self_critique=self_critique),
        )
        spinner_msg = (
            "Running specialists in parallel + synthesis · "
            f"{'Claude Sonnet 4.5' if use_real else 'fallback'}..."
        )
        with st.spinner(spinner_msg):
            try:
                narr, dt = orch.assess(row)
            except Exception as e:
                st.error(f"Scoring failed: {e}")
                return
        st.session_state["narr"] = narr
        st.session_state["dt"] = dt
        st.session_state["used_real"] = use_real
        st.rerun()

    if "narr" not in st.session_state:
        st.markdown(
            """
            <div style="background:white;border:1px solid #e2e8f0;
                        border-radius:12px;padding:2rem;text-align:center;
                        box-shadow:0 1px 3px rgba(15, 23, 42, 0.04);">
                <div style="font-size:3rem;">🏗️</div>
                <h3 style="margin:0.5rem 0;color:#0f172a;">
                    Ready to score an off-plan project
                </h3>
                <p style="color:#64748b;max-width:600px;margin:0.5rem auto;
                          font-size:0.9rem;line-height:1.5;">
                    Pick a sample from the simulated DLD corpus, or enter
                    custom features for a new project. The three specialist
                    agents will run in parallel against the regulator-curated
                    schema; the Narrative Synthesis Agent will reconcile them
                    using calibrated weights (DHA 0.40 · ESA 0.40 · MSA 0.20)
                    and enforce the citation invariant before emitting the
                    unified narrative.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_methodology()
        st.markdown(
            '<div class="app-footer">Multi-Agent GenAI · '
            'Reference POC · Citations grounded in DLD/RERA schema</div>',
            unsafe_allow_html=True,
        )
        return

    narr: UnifiedNarrative = st.session_state["narr"]
    dt: float = st.session_state["dt"]
    used_real_state: bool = st.session_state["used_real"]
    cite_idx = _build_citation_index(narr)

    # 1. KPI strip
    _render_kpi_strip(narr, dt, used_real_state)

    # 2. Charts row: gauge + radar
    _section_title("Risk profile")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Unified score**")
        st.plotly_chart(_gauge(narr.unified_risk, narr.risk_ci_low,
                                narr.risk_ci_high),
                        use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.markdown("**Sub-score profile**")
        st.plotly_chart(_radar(narr), use_container_width=True,
                        config={"displayModeBar": False})

    # 3. Specialist cards
    _render_specialists(narr)

    # 4. Signals chart — per-agent sub-plots so each scale fits its own range
    _section_title("Numeric signals · evidence base")
    sig_cols = st.columns(3)
    for col, p in zip(sig_cols, narr.partials):
        with col:
            badge_color = AGENT_COLORS[p.agent]
            st.markdown(
                f'<div style="font-size:0.75rem;color:#475569;'
                f'margin-bottom:0.3rem;">'
                f'<span style="background:{badge_color};color:white;'
                f'padding:0.1rem 0.45rem;border-radius:4px;'
                f'font-weight:700;font-size:0.65rem;'
                f'letter-spacing:0.05em;">{p.agent}</span> '
                f'&nbsp;<b>{AGENT_NAMES[p.agent]}</b></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _signals_chart_per_agent(p),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    # 5. Narrative + footnotes
    c1, c2 = st.columns([2, 1])
    with c1:
        _render_narrative(narr, cite_idx)
    with c2:
        _render_footnotes(narr, cite_idx)

    # 6. Methodology
    _render_methodology()

    # 7. Export
    _section_title("Export")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "📥 Narrative (JSON)",
            json.dumps(narr.model_dump(), indent=2, default=str),
            file_name=f"{narr.project_id}_narrative.json",
            mime="application/json",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "📝 Narrative (Markdown)",
            _narrative_to_markdown(narr, dt, used_real_state, cite_idx),
            file_name=f"{narr.project_id}_narrative.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with c3:
        n_sent = len(narr.sentences)
        n_cited = sum(1 for s in narr.sentences if s.citations)
        st.markdown(
            f"""
            <div style="padding:0.5rem 1rem;background:#ecfdf5;
                        border:1px solid #10b98140;border-radius:8px;
                        font-size:0.82rem;color:#065f46;text-align:center;">
                ✅ Citation invariant: {n_cited}/{n_sent} cited
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 8. Footer
    st.markdown(
        '<div class="app-footer">Multi-Agent GenAI · '
        'Reference POC · Citations grounded in DLD/RERA schema</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
