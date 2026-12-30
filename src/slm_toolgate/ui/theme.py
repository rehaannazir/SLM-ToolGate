"""Visual design tokens and global Streamlit CSS for ToolGuard."""
from __future__ import annotations

import streamlit as st

PALETTE = {
    "bg": "#0A0F14",
    "bg_secondary": "#0E151D",
    "panel": "#121C26",
    "raised": "#17232E",
    "border": "rgba(160,190,205,0.14)",
    "text": "#EAF2F5",
    "text_secondary": "#99ABB6",
    "text_muted": "#6F8290",
    "teal": "#67E3D0",
    "blue": "#80A7FF",
    "green": "#65D6A5",
    "amber": "#F0BC72",
    "rose": "#F07D85",
}

FONT_SANS = 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif'
FONT_MONO = '"Cascadia Code", Consolas, ui-monospace, monospace'

# Accent / border / text combinations for status pills and metric cards.
TONE_STYLES = {
    "neutral": ("#99ABB6", "rgba(153,171,182,0.10)", "rgba(160,190,205,0.20)"),
    "info": ("#80A7FF", "rgba(128,167,255,0.12)", "rgba(128,167,255,0.28)"),
    "execute": ("#65D6A5", "rgba(101,214,165,0.12)", "rgba(101,214,165,0.30)"),
    "pass": ("#65D6A5", "rgba(101,214,165,0.12)", "rgba(101,214,165,0.30)"),
    "abstain": ("#F0BC72", "rgba(240,188,114,0.12)", "rgba(240,188,114,0.30)"),
    "warn": ("#F0BC72", "rgba(240,188,114,0.12)", "rgba(240,188,114,0.30)"),
    "fail": ("#F07D85", "rgba(240,125,133,0.12)", "rgba(240,125,133,0.30)"),
}

GLOBAL_CSS = """
<style>
:root {
  --tg-bg: #0A0F14;
  --tg-bg-secondary: #0E151D;
  --tg-panel: #121C26;
  --tg-raised: #17232E;
  --tg-border: rgba(160,190,205,0.14);
  --tg-border-strong: rgba(160,190,205,0.24);
  --tg-text: #EAF2F5;
  --tg-text-secondary: #99ABB6;
  --tg-text-muted: #6F8290;
  --tg-teal: #67E3D0;
  --tg-blue: #80A7FF;
  --tg-green: #65D6A5;
  --tg-amber: #F0BC72;
  --tg-rose: #F07D85;
  --tg-radius: 14px;
  --tg-font: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
  --tg-mono: "Cascadia Code", Consolas, ui-monospace, monospace;
}

html, body, .stApp {
  background: var(--tg-bg) !important;
  color: var(--tg-text);
  font-family: var(--tg-font);
  -webkit-font-smoothing: antialiased;
}

/* Keep the custom shell clean: no deploy chrome, menu clutter, or footer. */
header[data-testid="stHeader"] {
  background: transparent !important;
  height: 0 !important;
  min-height: 0 !important;
}
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], #MainMenu, footer {
  display: none !important;
}
[data-testid="stAppViewContainer"] > .main { background: var(--tg-bg); }
.block-container {
  padding: 1.35rem 2.1rem 3.2rem 2.1rem !important;
  max-width: 1460px !important;
}

/* Typography */
h1, h2, h3, h4 {
  font-family: var(--tg-font) !important;
  color: var(--tg-text) !important;
  letter-spacing: -0.025em;
}
h1 { font-size: 1.8rem !important; font-weight: 680 !important; }
h2 { font-size: 1.36rem !important; font-weight: 650 !important; margin-top: 1.25rem !important; }
h3 { font-size: 1.06rem !important; font-weight: 640 !important; margin-top: 1.0rem !important; }
h4 { font-size: 0.95rem !important; font-weight: 640 !important; }
p, li, .stMarkdown { color: var(--tg-text-secondary); line-height: 1.62; }
strong { color: var(--tg-text); font-weight: 640; }
a { color: var(--tg-teal) !important; text-decoration: none; }
a:hover { text-decoration: underline; }
code {
  font-family: var(--tg-mono) !important;
  font-size: 0.82em !important;
  background: rgba(128,167,255,0.10) !important;
  color: #B9CCFF !important;
  border: 1px solid rgba(128,167,255,0.14);
  border-radius: 5px;
  padding: 0.08rem 0.32rem;
}
hr { border-color: var(--tg-border) !important; margin: 1.15rem 0 !important; }
[data-testid="stCaptionContainer"], .stCaption, caption {
  color: var(--tg-text-muted) !important;
  font-size: 0.78rem !important;
  line-height: 1.5;
}

/* Sidebar shell */
section[data-testid="stSidebar"] {
  background: var(--tg-bg-secondary) !important;
  border-right: 1px solid var(--tg-border);
  width: 278px !important;
  min-width: 278px !important;
}
section[data-testid="stSidebar"] > div { width: 100%; }
[data-testid="stSidebarContent"] { padding: 1.05rem 0.85rem 1rem 0.85rem; }
[data-testid="stSidebarHeader"] { height: 0 !important; min-height: 0 !important; padding: 0 !important; }
.tg-sidebar-brand { padding: 0.35rem 0.3rem 0.85rem 0.3rem; }
.tg-brand-mark {
  width: 34px; height: 34px; border-radius: 10px;
  display: inline-flex; align-items: center; justify-content: center;
  background: linear-gradient(145deg, rgba(103,227,208,0.22), rgba(128,167,255,0.12));
  border: 1px solid rgba(103,227,208,0.38);
  color: var(--tg-teal); font-size: 0.86rem; font-weight: 760;
  letter-spacing: -0.03em; margin-right: 9px;
  box-shadow: 0 0 22px rgba(103,227,208,0.10);
}
.tg-brand-wrap { display: flex; align-items: center; }
.tg-brand-name { font-size: 1.02rem; font-weight: 680; color: var(--tg-text); letter-spacing: -0.025em; line-height: 1.15; }
.tg-brand-sub { font-size: 0.69rem; color: var(--tg-text-muted); letter-spacing: 0.03em; margin-top: 2px; }
.tg-nav-section {
  font-size: 0.63rem; font-weight: 650; letter-spacing: 0.13em;
  text-transform: uppercase; color: #556672;
  margin: 0.72rem 0 0.28rem 0.22rem;
}
section[data-testid="stSidebar"] .stButton { margin: 0 0 0.14rem 0; }
section[data-testid="stSidebar"] .stButton button {
  width: 100%; justify-content: flex-start; text-align: left;
  min-height: 2.12rem; padding: 0.38rem 0.7rem;
  border-radius: 9px; border: 1px solid transparent;
  background: transparent; color: var(--tg-text-secondary);
  font-family: var(--tg-font); font-size: 0.845rem; font-weight: 520;
  letter-spacing: 0.005em; box-shadow: none; transition: all 140ms ease;
}
section[data-testid="stSidebar"] .stButton button:hover {
  background: rgba(160,190,205,0.065); color: var(--tg-text);
  border-color: rgba(160,190,205,0.10);
}
section[data-testid="stSidebar"] .stButton button[kind="primary"],
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"],
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(90deg, rgba(103,227,208,0.14), rgba(103,227,208,0.055));
  color: var(--tg-teal); border: 1px solid rgba(103,227,208,0.26);
  font-weight: 630; box-shadow: inset 2px 0 0 var(--tg-teal);
}
section[data-testid="stSidebar"] .stButton button:focus {
  box-shadow: none !important; outline: none !important;
}
section[data-testid="stSidebar"] .stButton button p {
  color: inherit !important;
}
.tg-sidebar-policy {
  background: var(--tg-panel); border: 1px solid var(--tg-border);
  border-radius: 12px; padding: 0.72rem 0.78rem; margin-top: 0.7rem;
  font-size: 0.72rem; line-height: 1.55; color: var(--tg-text-secondary);
}
.tg-sidebar-policy strong { display:block; color: var(--tg-text); font-size: 0.72rem; letter-spacing: 0.02em; margin-bottom: 0.25rem; }
.tg-sidebar-policy code { background: rgba(103,227,208,.10) !important; color: #9DF1E4 !important; border-color: rgba(103,227,208,.18); }
.tg-sidebar-status { display:flex; align-items:center; gap:7px; font-size:0.68rem; color:var(--tg-text-muted); margin-top:0.55rem; line-height:1.4; }
.tg-status-dot { width:6px; height:6px; border-radius:50%; background:var(--tg-green); box-shadow:0 0 8px rgba(101,214,165,.55); flex:none; }
.tg-status-dot.warn { background:var(--tg-amber); box-shadow:0 0 8px rgba(240,188,114,.5); }
.tg-sidebar-footer { font-size:0.65rem; color:#53636f; line-height:1.45; padding:0.65rem 0.25rem 0; margin-top:0.35rem; }

/* Main buttons (Streamlit 1.52 renders the main container as section[data-testid="stMain"]) */
section[data-testid="stMain"] .stButton button,
section[data-testid="stMain"] .stDownloadButton button,
.main .stButton button, .main .stDownloadButton button {
  border-radius: 9px; font-family: var(--tg-font); font-weight: 600;
  font-size: 0.82rem; letter-spacing: 0.005em; min-height: 2.35rem;
  border: 1px solid var(--tg-border-strong);
  background: var(--tg-panel); color: var(--tg-text);
  transition: all 140ms ease;
}
section[data-testid="stMain"] .stButton button:hover,
section[data-testid="stMain"] .stDownloadButton button:hover,
.main .stButton button:hover {
  border-color: rgba(103,227,208,0.38) !important; color: var(--tg-teal) !important;
  background: rgba(23,35,46,0.96) !important;
}
section[data-testid="stMain"] .stButton button[kind="primary"],
section[data-testid="stMain"] .stButton button[data-testid="stBaseButton-primary"],
section[data-testid="stMain"] .stButton button[data-testid="stBaseButton-primaryFormSubmit"],
.main .stButton button[kind="primary"],
.main .stButton button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #67E3D0, #7CE8D8) !important;
  color: #071114 !important; border: 1px solid rgba(103,227,208,0.75) !important;
  font-weight: 720; box-shadow: 0 6px 20px rgba(103,227,208,0.12);
}
section[data-testid="stMain"] .stButton button[kind="primary"]:hover,
section[data-testid="stMain"] .stButton button[data-testid="stBaseButton-primary"]:hover,
section[data-testid="stMain"] .stButton button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
.main .stButton button[kind="primary"]:hover {
  background: linear-gradient(135deg, #7EEBDD, #67E3D0) !important;
  color: #061013 !important;
}
section[data-testid="stMain"] .stButton button p,
section[data-testid="stMain"] .stDownloadButton button p {
  color: inherit !important;
}

/* Inputs */
[data-baseweb="select"] > div, [data-baseweb="base-input"], [data-baseweb="input"] {
  background: var(--tg-panel) !important;
  border-color: var(--tg-border) !important;
  color: var(--tg-text) !important;
  border-radius: 9px !important;
}
[data-baseweb="select"] span, [data-baseweb="select"] input { color: var(--tg-text) !important; }
[data-baseweb="tag"] {
  background: rgba(103,227,208,0.12) !important;
  color: #A5F3E8 !important;
  border: 1px solid rgba(103,227,208,0.20);
}
[data-testid="stSelectbox"] label p, [data-testid="stMultiSelect"] label p, .stSelectbox label p {
  color: var(--tg-text-secondary) !important; font-size: 0.78rem !important; font-weight: 560;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.2rem; border-bottom: 1px solid var(--tg-border);
  padding-bottom: 0; margin-bottom: 0.95rem;
}
.stTabs [data-baseweb="tab"] {
  height: 2.35rem; padding: 0 0.85rem; border-radius: 8px 8px 0 0;
  color: var(--tg-text-muted) !important; font-family: var(--tg-font);
  font-size: 0.82rem; font-weight: 560; background: transparent;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--tg-text) !important; background: rgba(160,190,205,0.045); }
.stTabs [aria-selected="true"] {
  color: var(--tg-teal) !important; font-weight: 640 !important;
  background: rgba(103,227,208,0.07) !important;
}
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--tg-teal) !important; height: 2px !important; }
.stTabs [data-baseweb="tab-border"] { background-color: transparent !important; }

/* Dataframes, expanders, charts, alerts */
[data-testid="stDataFrame"] {
  border: 1px solid var(--tg-border); border-radius: 11px; overflow: hidden;
  background: var(--tg-panel);
}
[data-testid="stDataFrame"] * { font-family: var(--tg-font); }
[data-testid="stExpander"] {
  border: 1px solid var(--tg-border) !important; border-radius: 10px !important;
  background: rgba(18,28,38,0.72) !important; overflow: hidden;
}
[data-testid="stExpander"] summary { color: var(--tg-text-secondary) !important; font-size: 0.82rem !important; }
[data-testid="stExpander"] summary:hover { color: var(--tg-teal) !important; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] { border-top: 1px solid var(--tg-border); }
.stPlotlyChart, [data-testid="stPlotlyChart"] {
  background: var(--tg-bg-secondary); border: 1px solid var(--tg-border);
  border-radius: 14px; padding: 0.25rem 0.35rem 0.1rem 0.35rem;
  overflow: hidden;
}
[data-testid="stImage"] img {
  border-radius: 10px; border: 1px solid var(--tg-border);
  background: #ffffff;
}
[data-testid="stImage"] { margin-bottom: 0.25rem; }
[data-testid="stAlert"] {
  background: var(--tg-panel) !important; border: 1px solid var(--tg-border) !important;
  border-radius: 11px !important; color: var(--tg-text-secondary) !important;
  padding: 0.75rem 0.95rem !important;
}
[data-testid="stAlert"] p { color: var(--tg-text-secondary) !important; font-size: 0.85rem; margin: 0; }
[data-testid="stSpinner"] { color: var(--tg-teal) !important; }
.stSpinner > div { border-top-color: var(--tg-teal) !important; }

/* Reusable page header */
.tg-page-header {
  display: flex; justify-content: space-between; align-items: flex-start;
  gap: 22px; padding: 0.15rem 0 1.05rem 0; margin-bottom: 0.55rem;
  border-bottom: 1px solid var(--tg-border);
}
.tg-page-header-main { min-width: 0; }
.tg-eyebrow {
  font-size: 0.66rem; font-weight: 680; letter-spacing: 0.16em;
  text-transform: uppercase; color: var(--tg-teal); margin-bottom: 0.35rem;
}
.tg-page-title {
  font-size: 1.88rem; line-height: 1.12; letter-spacing: -0.035em;
  color: var(--tg-text); font-weight: 680; margin: 0 0 0.38rem 0;
}
.tg-page-desc {
  font-size: 0.89rem; line-height: 1.56; color: var(--tg-text-secondary);
  max-width: 860px; margin: 0;
}
.tg-chip-row { display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; max-width: 430px; padding-top: 0.25rem; }
.tg-chip {
  display: inline-flex; align-items: center; gap: 5px;
  border-radius: 999px; padding: 0.22rem 0.58rem;
  font-size: 0.67rem; font-weight: 620; letter-spacing: 0.015em;
  white-space: nowrap; border: 1px solid;
}
.tg-chip-neutral { color: #A9BAC4; background: rgba(153,171,182,0.08); border-color: rgba(160,190,205,0.16); }
.tg-chip-info { color: #A8C4FF; background: rgba(128,167,255,0.10); border-color: rgba(128,167,255,0.22); }
.tg-chip-execute, .tg-chip-pass { color: #8BE9C1; background: rgba(101,214,165,0.10); border-color: rgba(101,214,165,0.24); }
.tg-chip-abstain, .tg-chip-warn { color: #F3CC92; background: rgba(240,188,114,0.10); border-color: rgba(240,188,114,0.24); }
.tg-chip-fail { color: #F69CA2; background: rgba(240,125,133,0.10); border-color: rgba(240,125,133,0.24); }

/* Section headings */
.tg-section { margin: 1.2rem 0 0.65rem 0; }
.tg-section-title {
  font-size: 1.04rem; font-weight: 640; letter-spacing: -0.015em;
  color: var(--tg-text); line-height: 1.3; margin: 0;
}
.tg-section-desc { font-size: 0.79rem; color: var(--tg-text-muted); line-height: 1.5; margin-top: 0.22rem; }

/* Metric cards */
.tg-metric-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(172px, 1fr));
  gap: 11px; margin: 0.55rem 0 0.9rem 0; align-items: stretch;
}
.tg-metric {
  position: relative; min-height: 112px; height: 100%;
  background: linear-gradient(180deg, rgba(23,35,46,0.84), rgba(18,28,38,0.98));
  border: 1px solid var(--tg-border); border-radius: var(--tg-radius);
  padding: 0.82rem 0.95rem 0.8rem 1.05rem; overflow: hidden;
  box-shadow: 0 8px 26px rgba(0,0,0,0.14);
}
.tg-metric::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
  background: var(--tg-accent, #99ABB6);
}
.tg-metric-label {
  font-size: 0.66rem; font-weight: 650; letter-spacing: 0.085em;
  text-transform: uppercase; color: var(--tg-text-muted); line-height: 1.35;
}
.tg-metric-value {
  font-size: 1.52rem; line-height: 1.18; font-weight: 650;
  letter-spacing: -0.035em; color: var(--tg-text); margin-top: 0.32rem;
}
.tg-metric-helper {
  font-size: 0.71rem; line-height: 1.42; color: var(--tg-text-muted);
  margin-top: 0.35rem;
}

/* Cards, callouts, panels */
.tg-card {
  background: var(--tg-panel); border: 1px solid var(--tg-border);
  border-radius: var(--tg-radius); padding: 0.92rem 1.02rem;
}
.tg-callout {
  display: flex; gap: 11px; align-items: flex-start;
  background: var(--tg-panel); border: 1px solid var(--tg-border);
  border-left: 3px solid var(--tg-accent, #80A7FF);
  border-radius: 11px; padding: 0.74rem 0.9rem; margin: 0.45rem 0 0.75rem 0;
  font-size: 0.81rem; line-height: 1.55; color: var(--tg-text-secondary);
}
.tg-callout-body { flex: 1; min-width: 0; }
.tg-callout strong, .tg-callout-title { color: var(--tg-text); font-weight: 640; }
.tg-callout-title { margin-right: 0.25rem; }
.tg-pill {
  display: inline-flex; align-items: center; border-radius: 999px;
  padding: 0.16rem 0.5rem; font-size: 0.66rem; font-weight: 650;
  border: 1px solid; white-space: nowrap;
}
.tg-panel {
  background: var(--tg-panel); border: 1px solid var(--tg-border);
  border-radius: var(--tg-radius); padding: 0.95rem 1.02rem;
}

/* Pipeline / step cards */
.tg-step-grid {
  display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 9px; margin: 0.55rem 0 0.85rem 0;
}
.tg-step-grid.g4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.tg-step-grid.g3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.tg-step-grid.g2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.tg-step {
  background: rgba(18,28,38,0.92); border: 1px solid var(--tg-border);
  border-top: 2px solid rgba(103,227,208,0.42); border-radius: 12px;
  padding: 0.72rem 0.78rem; min-height: 124px;
}
.tg-step-tag {
  font-size: 0.61rem; font-weight: 700; letter-spacing: 0.12em;
  text-transform: uppercase; color: var(--tg-teal);
}
.tg-step-title { font-size: 0.82rem; font-weight: 640; color: var(--tg-text); margin: 0.26rem 0 0.28rem 0; line-height: 1.3; }
.tg-step-body { font-size: 0.72rem; color: var(--tg-text-muted); line-height: 1.46; }

/* Stage cards for methodology */
.tg-stage-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin: 0.5rem 0 0.8rem 0; }
.tg-stage-card {
  background: var(--tg-panel); border: 1px solid var(--tg-border);
  border-radius: 13px; padding: 0.85rem 0.92rem;
}
.tg-stage-head { display: flex; align-items: center; gap: 8px; margin-bottom: 0.28rem; }
.tg-stage-num {
  width: 22px; height: 22px; border-radius: 6px; display: inline-flex;
  align-items: center; justify-content: center; font-size: 0.68rem; font-weight: 720;
  color: #071215; background: var(--tg-teal); flex: none;
}
.tg-stage-title { font-size: 0.88rem; font-weight: 640; color: var(--tg-text); }
.tg-stage-purpose { font-size: 0.76rem; color: var(--tg-text-secondary); line-height: 1.5; margin-bottom: 0.42rem; }
.tg-stage-row { display: grid; grid-template-columns: 76px 1fr; gap: 6px; padding: 0.16rem 0; border-top: 1px solid rgba(160,190,205,0.07); font-size: 0.71rem; line-height: 1.46; }
.tg-stage-key { color: var(--tg-text-muted); text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.59rem; font-weight: 650; padding-top: 2px; }
.tg-stage-val { color: var(--tg-text-secondary); }

/* Formula / policy cards */
.tg-formula {
  background: linear-gradient(135deg, rgba(18,28,38,0.98), rgba(14,21,29,0.98));
  border: 1px solid rgba(103,227,208,0.20); border-radius: 13px;
  padding: 0.85rem 1rem; font-family: var(--tg-mono); font-size: 0.79rem;
  line-height: 1.72; color: #C5D6DD; white-space: pre-wrap;
}
.tg-formula .hl { color: var(--tg-teal); }

/* Grouped feature inspector */
.tg-feature-group { margin: 0.5rem 0 0.66rem 0; }
.tg-feature-group-title {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 0.68rem; font-weight: 670; letter-spacing: 0.09em;
  text-transform: uppercase; color: var(--tg-text-secondary);
  margin-bottom: 0.3rem;
}
.tg-feature-table { width: 100%; border-collapse: collapse; font-size: 0.74rem; }
.tg-feature-table td { padding: 0.32rem 0.35rem; border-top: 1px solid rgba(160,190,205,0.075); vertical-align: top; }
.tg-feature-name { color: var(--tg-text); font-family: var(--tg-mono); font-size: 0.7rem; }
.tg-feature-desc { color: var(--tg-text-muted); font-size: 0.65rem; line-height: 1.35; margin-top: 1px; }
.tg-feature-value { text-align: right; color: var(--tg-text); font-family: var(--tg-mono); font-size: 0.72rem; white-space: nowrap; }
.tg-feature-status { text-align: right; width: 82px; }
.tg-missing { color: var(--tg-amber); font-size: 0.62rem; font-weight: 650; }
.tg-supplied { color: #607480; font-size: 0.62rem; }

/* Result panel, gauge, revealed outcome */
.tg-decision-panel {
  border-radius: 14px; border: 1px solid var(--tg-border);
  padding: 0.95rem 1.08rem; margin: 0.45rem 0 0.75rem 0;
  background: var(--tg-panel); border-left: 3px solid var(--tg-accent, #67E3D0);
}
.tg-decision-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; flex-wrap: wrap; }
.tg-decision-eyebrow { font-size: 0.63rem; font-weight: 660; letter-spacing: 0.11em; text-transform: uppercase; color: var(--tg-text-muted); }
.tg-decision-value { font-size: 2.0rem; font-weight: 700; letter-spacing: -0.04em; color: var(--tg-accent, #67E3D0); line-height: 1.15; margin: 0.12rem 0 0.22rem 0; }
.tg-decision-rule { font-size: 0.82rem; color: var(--tg-text-secondary); line-height: 1.5; }
.tg-decision-meta { display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; }
.tg-gauge { margin: 0.65rem 0 0.35rem 0; }
.tg-gauge-track {
  position: relative; height: 14px; border-radius: 999px;
  background: rgba(160,190,205,0.10); border: 1px solid rgba(160,190,205,0.13);
  margin: 1.65rem 0 1.55rem 0; overflow: visible;
}
.tg-gauge-fill { height: 12px; border-radius: 999px; min-width: 2px; }
.tg-gauge-lambda { position: absolute; top: -5px; bottom: -5px; width: 2px; }
.tg-gauge-lambda::after { content: ""; position: absolute; left: -3px; top: -4px; width: 8px; height: 8px; border-radius: 50%; }
.tg-gauge-label { position: absolute; top: -1.45rem; transform: translateX(-50%); font-size: 0.65rem; font-weight: 630; white-space: nowrap; }
.tg-gauge-raw { position: absolute; top: -5px; bottom: -5px; width: 1px; opacity: 0.8; }
.tg-gauge-axis { display: flex; justify-content: space-between; font-size: 0.62rem; color: var(--tg-text-muted); margin-top: -0.8rem; }

/* Tables rendered in HTML */
.tg-table-wrap { border: 1px solid var(--tg-border); border-radius: 11px; overflow-x: auto; overflow-y: hidden; background: var(--tg-panel); }
.tg-table { width: 100%; border-collapse: collapse; font-size: 0.76rem; }
.tg-table th {
  text-align: left; font-size: 0.62rem; font-weight: 660; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--tg-text-muted);
  padding: 0.55rem 0.7rem; background: rgba(23,35,46,0.65);
  border-bottom: 1px solid var(--tg-border); white-space: nowrap;
}
.tg-table td { padding: 0.52rem 0.7rem; border-top: 1px solid rgba(160,190,205,0.075); color: var(--tg-text-secondary); vertical-align: top; }
.tg-table tr:first-child td { border-top: none; }
.tg-table td.mono, .tg-mono { font-family: var(--tg-mono); font-size: 0.71rem; }
.tg-table td.num { text-align: right; font-variant-numeric: tabular-nums; color: var(--tg-text); }

/* Sidebar / main responsive adjustments */
@media (max-width: 1180px) {
  .block-container { padding-left: 1.35rem !important; padding-right: 1.35rem !important; }
  .tg-step-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .tg-step-grid.g4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tg-page-title { font-size: 1.68rem; }
}
@media (max-width: 860px) {
  .tg-page-header { flex-direction: column; gap: 10px; }
  .tg-chip-row { justify-content: flex-start; max-width: none; }
  .tg-stage-grid, .tg-step-grid, .tg-step-grid.g4, .tg-step-grid.g3, .tg-step-grid.g2 { grid-template-columns: 1fr; }
}
</style>
"""


def inject_theme() -> None:
    """Inject the shared dark theme stylesheet into the Streamlit page."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
