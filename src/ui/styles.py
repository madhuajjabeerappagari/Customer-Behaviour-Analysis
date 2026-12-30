"""Clean professional light-theme CSS with navy blue and purple accents."""

import html
from typing import List

import streamlit as st


def inject_dashboard_styles() -> None:
    """Apply responsive, modern executive dashboard styles."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.4rem;
                padding-bottom: 5.5rem;
                max-width: 1320px;
            }
            /* Keep bottom chat input bar clearly visible above Streamlit Cloud overlays */
            div[data-testid="stBottom"] {
                background: #F4F6FB;
                border-top: 1px solid #E2E8F0;
                padding-bottom: 0.45rem;
                z-index: 90;
            }
            div[data-testid="stChatInput"] {
                max-width: 1200px;
                margin: 0 auto;
            }
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0F172A 0%, #1E1B4B 100%);
                color: #F8FAFC;
            }
            section[data-testid="stSidebar"] * {
                color: #E2E8F0;
            }
            section[data-testid="stSidebar"] .stRadio label {
                background: rgba(255, 255, 255, 0.04);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 10px;
                padding: 0.45rem 0.65rem;
                margin-bottom: 0.25rem;
                transition: all 0.15s ease;
            }
            section[data-testid="stSidebar"] .stRadio label:hover {
                background: rgba(124, 58, 237, 0.25);
                border-color: rgba(167, 139, 250, 0.5);
            }
            section[data-testid="stSidebar"] hr {
                border-color: rgba(255, 255, 255, 0.14);
            }
            .hero-banner {
                background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 52%, #6D28D9 100%);
                color: #FFFFFF;
                padding: 1.85rem 2.1rem;
                border-radius: 18px;
                margin-bottom: 1.25rem;
                box-shadow: 0 14px 32px -12px rgba(30, 27, 75, 0.42);
            }
            .hero-chip {
                display: inline-block;
                background: rgba(255, 255, 255, 0.16);
                color: #EDE9FE;
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                padding: 0.28rem 0.75rem;
                border-radius: 999px;
                margin-bottom: 0.75rem;
            }
            .hero-title {
                font-size: 1.75rem;
                font-weight: 800;
                line-height: 1.22;
                margin: 0 0 0.5rem 0;
                color: #FFFFFF;
            }
            .hero-subtitle {
                font-size: 0.96rem;
                line-height: 1.58;
                color: #E2E8F0;
                margin: 0;
                max-width: 860px;
            }
            .kpi-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 3px solid #5B21B6;
                border-radius: 14px;
                padding: 1rem 1.15rem;
                box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
                margin-bottom: 0.85rem;
            }
            .kpi-card-navy {
                border-top-color: #1E3A8A;
            }
            .kpi-label {
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #64748B;
                margin-bottom: 0.35rem;
            }
            .kpi-value {
                font-size: 1.52rem;
                font-weight: 800;
                color: #0F172A;
                line-height: 1.15;
            }
            .kpi-sub {
                font-size: 0.78rem;
                color: #5B21B6;
                margin-top: 0.3rem;
                font-weight: 500;
            }
            .info-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 14px;
                padding: 1.15rem 1.3rem;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
                margin-bottom: 0.9rem;
            }
            .rec-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-left: 4px solid #6D28D9;
                border-radius: 12px;
                padding: 0.95rem 1.15rem;
                margin-bottom: 0.7rem;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
            }
            .rec-title {
                font-size: 0.98rem;
                font-weight: 700;
                color: #0F172A;
                margin: 0 0 0.25rem 0;
            }
            .rec-meta {
                display: inline-block;
                background: #EDE9FE;
                color: #5B21B6;
                font-size: 0.72rem;
                font-weight: 700;
                padding: 0.16rem 0.55rem;
                border-radius: 999px;
                margin-right: 0.35rem;
            }
            .rec-meta-blue {
                background: #DBEAFE;
                color: #1E3A8A;
            }
            .rec-reason {
                font-size: 0.86rem;
                color: #475569;
                line-height: 1.48;
                margin: 0.45rem 0 0 0;
            }
            .sidebar-status {
                background: rgba(255, 255, 255, 0.07);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 12px;
                padding: 0.8rem 0.9rem;
                font-size: 0.82rem;
                line-height: 1.65;
            }
            .section-heading {
                font-size: 1.18rem;
                font-weight: 700;
                color: #0F172A;
                margin: 0.6rem 0 0.35rem 0;
            }
            .footer-bar {
                text-align: center;
                color: #64748B;
                font-size: 0.8rem;
                margin-top: 2rem;
                padding-top: 0.9rem;
                border-top: 1px solid #E2E8F0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badge: str = "Data Mining & AI Suite") -> None:
    """Render the executive navy-to-purple hero banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-chip">{html.escape(badge)}</div>
            <h1 class="hero-title">{html.escape(title)}</h1>
            <p class="hero-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "purple",
) -> None:
    """Render a crisp KPI metric card with navy or purple top accent."""
    cls = "kpi-card kpi-card-navy" if accent == "navy" else "kpi-card"
    sub_html = f'<div class="kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation_card(
    product: str,
    method: str,
    reason: str,
    badges: List[str],
) -> None:
    """Render an explainable AI product recommendation card."""
    badge_html = "".join(
        f'<span class="rec-meta {"rec-meta-blue" if i % 2 else ""}">{html.escape(b)}</span>'
        for i, b in enumerate(badges)
    )
    st.markdown(
        f"""
        <div class="rec-card">
            <p class="rec-title">{html.escape(product)}</p>
            <div>
                <span class="rec-meta">{html.escape(method)}</span>
                {badge_html}
            </div>
            <p class="rec-reason">{html.escape(reason)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
