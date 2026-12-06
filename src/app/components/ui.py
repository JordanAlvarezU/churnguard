"""Sistema de diseño de ChurnGuard: estilos y componentes reutilizables."""

from __future__ import annotations

import base64

import streamlit as st

from src.config import FIGURES_DIR

PRIMARY = "#0f766e"
DARK = "#0f172a"
MUTED = "#64748b"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --cg-primary: #0f766e;
  --cg-primary-dark: #0b4f4a;
  --cg-accent: #f59e0b;
  --cg-danger: #dc2626;
  --cg-ink: #0f172a;
  --cg-muted: #64748b;
  --cg-line: #e2e8f0;
  --cg-bg: #f7f9fc;
}

html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp { background: var(--cg-bg); }
.block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1180px; padding-left: 2rem; padding-right: 2rem; }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* ---------------------------------------------------------------- sidebar */
[data-testid="stSidebar"] {
  background: #ffffff;
  border-right: 1px solid var(--cg-line);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }

.cg-brand { display:flex; align-items:center; gap:10px; padding: 4px 2px 14px 2px; }
.cg-brand-mark {
  width: 38px; height: 38px; border-radius: 11px;
  background: linear-gradient(135deg, #0f766e, #14b8a6);
  color:#fff; display:flex; align-items:center; justify-content:center;
  font-weight: 800; font-size: 17px; letter-spacing: -0.5px;
  box-shadow: 0 6px 16px rgba(15,118,110,.25);
}
.cg-brand-name { font-weight: 800; font-size: 17px; color: var(--cg-ink); line-height:1.1; }
.cg-brand-sub { font-size: 11px; color: var(--cg-muted); margin-top:2px; letter-spacing:.02em; }

.cg-side-card {
  background: #f0fdfa; border: 1px solid #ccfbf1; border-radius: 12px;
  padding: 12px 13px; margin-top: 10px;
}
.cg-side-card .t { font-size: 11px; font-weight: 700; color: #0f766e; text-transform: uppercase; letter-spacing:.06em; }
.cg-side-card .v { font-size: 13px; color: #134e4a; margin-top: 4px; line-height: 1.45; }

/* ------------------------------------------------------------------ hero */
.cg-hero {
  position: relative; overflow: hidden;
  background: linear-gradient(120deg, #0b3f3b 0%, #0f766e 55%, #0d9488 100%);
  border-radius: 22px; padding: 40px 42px 36px 42px; color: #fff;
  box-shadow: 0 20px 40px -24px rgba(15,118,110,.55);
}
.cg-hero:after {
  content:""; position:absolute; right:-90px; top:-110px; width:320px; height:320px;
  background: radial-gradient(circle, rgba(255,255,255,.18), transparent 65%);
}
.cg-hero .eyebrow {
  display:inline-flex; align-items:center; gap:8px;
  font-size: 11px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  color: #a7f3d0; margin-bottom: 14px;
}
.cg-hero h1 { font-size: clamp(27px, 4.6vw, 42px); line-height: 1.05; margin: 0 0 12px 0; font-weight: 800; letter-spacing: -1.2px; }
.cg-hero p { font-size: 15px; line-height: 1.6; margin: 0; color: #d1fae5; max-width: 720px; }
.cg-hero .meta { margin-top: 22px; display:flex; flex-wrap:wrap; gap:10px; }
.cg-hero .chip {
  background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.22);
  padding: 5px 11px; border-radius: 999px; font-size: 11.5px; font-weight: 600; color:#ecfdf5;
}

/* --------------------------------------------------------------- headings */
.cg-section { margin: 6px 0 2px 0; }
.cg-kicker {
  font-size: 11px; font-weight: 800; letter-spacing: .11em; text-transform: uppercase;
  color: var(--cg-primary); margin-bottom: 6px;
}
.cg-section h2 { font-size: 27px; font-weight: 800; color: var(--cg-ink); margin: 0 0 6px 0; letter-spacing: -.6px; }
.cg-section p { color: var(--cg-muted); font-size: 14px; margin: 0; line-height: 1.6; }
.cg-divider { height:1px; background: var(--cg-line); margin: 22px 0 6px 0; }

/* ----------------------------------------------------------------- cards */
.cg-card {
  background: #fff; border: 1px solid var(--cg-line); border-radius: 16px;
  padding: 20px 22px; height: 100%;
  box-shadow: 0 1px 2px rgba(15,23,42,.03);
}
.cg-card h4 { margin: 0 0 8px 0; font-size: 14.5px; color: var(--cg-ink); font-weight: 700; }
.cg-card p { margin: 0; font-size: 13px; color: var(--cg-muted); line-height: 1.55; }
.cg-card .icon {
  width: 34px; height: 34px; border-radius: 10px; display:flex; align-items:center;
  justify-content:center; background:#f0fdfa; margin-bottom:12px; font-size:17px;
}

.cg-metric {
  background:#fff; border:1px solid var(--cg-line); border-radius: 15px;
  padding: 16px 17px 15px 17px; height:100%;
  box-shadow: 0 1px 2px rgba(15,23,42,.03);
}
.cg-metric .label { font-size: 11px; font-weight: 700; letter-spacing:.05em; text-transform: uppercase; color: var(--cg-muted); }
.cg-metric .value { font-size: clamp(21px, 2.4vw, 27px); font-weight: 800; color: var(--cg-ink); line-height:1.25; margin-top:4px; letter-spacing:-.7px; white-space: nowrap; }
.cg-metric .hint { font-size: 11.5px; color: var(--cg-muted); margin-top: 3px; line-height:1.4; }
.cg-metric .value.good { color: var(--cg-primary); }
.cg-metric .value.warn { color: #b45309; }

/* ------------------------------------------------------------------ pills */
.cg-pill {
  display:inline-block; padding: 3px 10px; border-radius: 999px;
  font-size: 11.5px; font-weight: 700; letter-spacing:.01em;
}
.cg-pill.ok { background:#ecfdf5; color:#047857; border:1px solid #a7f3d0; }
.cg-pill.warn { background:#fffbeb; color:#b45309; border:1px solid #fde68a; }
.cg-pill.bad { background:#fef2f2; color:#b91c1c; border:1px solid #fecaca; }
.cg-pill.info { background:#eff6ff; color:#1d4ed8; border:1px solid #bfdbfe; }
.cg-pill.neutral { background:#f1f5f9; color:#475569; border:1px solid #e2e8f0; }

/* -------------------------------------------------------------- quality q */
.cg-qc {
  background: #f8fafc; border: 1px solid var(--cg-line);
  border-left: 4px solid var(--cg-primary); border-radius: 12px;
  padding: 16px 18px; margin-top: 8px;
}
.cg-qc .head { display:flex; align-items:center; gap:8px; font-size:12px; font-weight:800;
  letter-spacing:.08em; text-transform:uppercase; color:var(--cg-primary); }
.cg-qc .body { font-size: 13px; color:#334155; line-height:1.6; margin-top:8px; }
.cg-qc ul { margin: 8px 0 0 0; padding-left: 18px; }
.cg-qc li { font-size: 13px; color:#334155; line-height:1.6; margin-bottom: 3px; }
.cg-qc b { color: #0f172a; }

/* --------------------------------------------------------------- results */
.cg-result {
  border-radius: 18px; padding: 24px 26px; color:#fff;
  background: linear-gradient(125deg, #0b3f3b, #0f766e);
  box-shadow: 0 16px 32px -22px rgba(15,118,110,.6);
}
.cg-result.alto { background: linear-gradient(125deg, #7f1d1d, #dc2626); box-shadow: 0 16px 32px -22px rgba(220,38,38,.55); }
.cg-result.medio { background: linear-gradient(125deg, #92400e, #f59e0b); box-shadow: 0 16px 32px -22px rgba(245,158,11,.5); }
.cg-result.bajo { background: linear-gradient(125deg, #115e59, #0d9488); }
.cg-result .tag { font-size: 11px; font-weight: 800; letter-spacing:.1em; text-transform:uppercase; opacity:.85; }
.cg-result h3 { margin: 6px 0 8px 0; font-size: 24px; font-weight: 800; letter-spacing:-.4px; }
.cg-result .prob { font-size: 54px; font-weight: 800; letter-spacing: -2px; line-height: 1; }
.cg-result .sub { font-size: 13px; opacity: .9; margin-top: 4px; }

.cg-action {
  display:flex; gap:10px; align-items:flex-start;
  padding: 11px 0; border-bottom: 1px dashed var(--cg-line);
}
.cg-action:last-child { border-bottom: none; }
.cg-action .n {
  flex: 0 0 22px; height:22px; border-radius:7px; background:#f0fdfa; color:#0f766e;
  font-size:11px; font-weight:800; display:flex; align-items:center; justify-content:center;
}
.cg-action .t { font-size: 13.3px; color:#1e293b; line-height:1.55; }

.cg-callout {
  background:#fff; border:1px solid var(--cg-line); border-radius:14px; padding:16px 18px;
}
.cg-callout .q { font-size: 13px; color:#334155; line-height:1.65; font-style: italic; }

/* --------------------------------------------------------------- controls */
.stButton > button {
  border-radius: 10px; border: 1px solid var(--cg-line); font-weight: 600;
  font-size: 13px; padding: 8px 14px; background:#fff; color:#0f172a;
  transition: all .15s ease;
}
.stButton > button:hover { border-color: var(--cg-primary); color: var(--cg-primary); }
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0f766e, #0d9488); color:#fff;
  border: none; box-shadow: 0 8px 18px -10px rgba(15,118,110,.7);
}
.stButton > button[kind="primary"]:hover { filter: brightness(1.04); color:#fff; }
div[data-testid="stForm"] { border: 1px solid var(--cg-line); border-radius: 16px; padding: 6px 6px 2px 6px; background:#fff; }
[data-baseweb="tab-list"] { gap: 4px; }
[data-baseweb="tab"] { border-radius: 8px 8px 0 0; font-size: 13px; font-weight: 600; }
.stTextInput input, .stNumberInput input { font-size: 13px; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border:1px solid var(--cg-line); }
[data-testid="stMarkdownContainer"] { min-width: 0; max-width: 100%; }
[data-testid="stExpander"] { border:1px solid var(--cg-line); border-radius:12px; background:#fff; }

/* ----------------------------------------------------------------- tables */
.cg-table-wrap { overflow-x:auto; width:100%; max-width:100%; min-width:0; background:#fff; border:1px solid var(--cg-line); border-radius:14px; }
.cg-table { width:100%; border-collapse: collapse; font-size: 12.8px; }
.cg-table thead th {
  background:#f8fafc; color:#475569; font-size:10.5px; font-weight:800;
  letter-spacing:.06em; text-transform:uppercase; padding:11px 12px; border-bottom:1px solid var(--cg-line);
  line-height:1.35;
}
.cg-table tbody td { padding:11px 14px; border-bottom:1px solid #f1f5f9; color:#334155; line-height:1.5; vertical-align:top; }
.cg-table tbody tr:last-child td { border-bottom:none; }
.cg-table tbody tr:hover { background:#f8fafc; }
.cg-table code { font-size:11.5px; background:#f1f5f9; padding:1px 5px; border-radius:5px; }

.cg-caption { font-size: 12px; color: var(--cg-muted); line-height: 1.55; margin-top: 6px; }

/* ---------------------------------------------------------------- figures */
.cg-figure { margin: 0; }
.cg-figure img {
  width: 100%; height: auto; display: block; background: #fff;
  border: 1px solid var(--cg-line); border-radius: 14px;
}
.cg-figure figcaption { margin-top: 8px; font-size: 12px; color: var(--cg-muted); line-height: 1.55; }
.cg-footer {
  margin-top: 46px; padding-top: 18px; border-top: 1px solid var(--cg-line);
  display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px;
  font-size: 11.5px; color: var(--cg-muted);
}
.cg-footer b { color:#334155; }

/* ------------------------------------------------------------------ grids */
.cg-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(var(--min, 190px), 1fr));
  gap: 12px;
  align-items: stretch;
}
.cg-grid > * { min-width: 0; }

.cg-phase {
  display: block; text-decoration: none !important;
  background:#fff; border:1px solid var(--cg-line); border-radius:16px;
  padding:18px 19px; height:100%;
  box-shadow: 0 1px 2px rgba(15,23,42,.03);
  transition: border-color .15s ease, transform .15s ease, box-shadow .15s ease;
}
.cg-phase:hover { border-color:#99f6e4; transform: translateY(-2px); box-shadow: 0 10px 24px -18px rgba(15,118,110,.45); }
.cg-phase .top { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }
.cg-phase .icon { width:34px; height:34px; border-radius:10px; background:#f0fdfa; display:flex; align-items:center; justify-content:center; font-size:17px; }
.cg-phase .num { font-size:10.5px; font-weight:800; color:#94a3b8; letter-spacing:.08em; }
.cg-phase h4 { margin:0 0 5px 0; font-size:14px; color:var(--cg-ink); font-weight:700; }
.cg-phase p { margin:0; font-size:12.4px; color:var(--cg-muted); line-height:1.5; }
.cg-phase .go { margin-top:9px; font-size:11.5px; font-weight:700; color:var(--cg-primary); }

@media (max-width: 1100px) {
  .block-container { padding-left: 1.4rem; padding-right: 1.4rem; }
}
@media (max-width: 900px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .cg-hero { padding: 30px 24px; }
  .cg-hero h1 { letter-spacing: -.8px; }
}
@media (max-width: 1000px) {
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 10px !important; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important;
  }
}
@media (max-width: 720px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.2rem; }
  .cg-hero { padding: 28px 22px; border-radius: 18px; }
  .cg-hero h1 { font-size: 30px; }
  .cg-hero p { font-size: 14px; }
  .cg-section h2 { font-size: 22px; }
  .cg-result .prob { font-size: 42px; }
  .cg-metric .value { font-size: 23px; }
}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def brand() -> None:
    st.markdown(
        """
        <div class="cg-brand">
          <div class="cg-brand-mark">CG</div>
          <div>
            <div class="cg-brand-name">ChurnGuard</div>
            <div class="cg-brand-sub">Retención con Machine Learning</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(eyebrow: str, title: str, subtitle: str, chips: list[str] | None = None) -> None:
    chips_html = "".join(f'<span class="chip">{chip}</span>' for chip in (chips or []))
    st.markdown(
        f"""
        <div class="cg-hero">
          <div class="eyebrow">{eyebrow}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
          <div class="meta">{chips_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(kicker: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="cg-section">
          <div class="cg-kicker">{kicker}</div>
          <h2>{title}</h2>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def spacer(height: int = 16) -> None:
    st.markdown(f'<div style="height:{height}px"></div>', unsafe_allow_html=True)


def card(icon: str, title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="cg-card">
          <div class="icon">{icon}</div>
          <h4>{title}</h4>
          <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, hint: str = "", tone: str = "") -> None:
    st.markdown(
        f"""
        <div class="cg-metric">
          <div class="label">{label}</div>
          <div class="value {tone}">{value}</div>
          <div class="hint">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_grid(items: list[dict], min_width: int = 160) -> None:
    """Rejilla de tarjetas de métricas que se adapta al ancho disponible."""
    cells = "".join(
        f'<div class="cg-metric"><div class="label">{item["label"]}</div>'
        f'<div class="value {item.get("tone", "")}">{item["value"]}</div>'
        f'<div class="hint">{item.get("hint", "")}</div></div>'
        for item in items
    )
    st.markdown(
        f'<div class="cg-grid" style="--min:{min_width}px">{cells}</div>',
        unsafe_allow_html=True,
    )


def card_grid(items: list[dict], min_width: int = 200) -> None:
    """Rejilla de tarjetas informativas (icono, título, texto)."""
    cells = "".join(
        f'<div class="cg-card"><div class="icon">{item.get("icon", "•")}</div>'
        f'<h4>{item["title"]}</h4><p>{item["body"]}</p></div>'
        for item in items
    )
    st.markdown(
        f'<div class="cg-grid" style="--min:{min_width}px">{cells}</div>',
        unsafe_allow_html=True,
    )


def pill(text: str, kind: str = "neutral") -> str:
    return f'<span class="cg-pill {kind}">{text}</span>'


def quality_control(verification: str, checks: list[str]) -> None:
    items = "".join(f"<li>{check}</li>" for check in checks)
    st.markdown(
        f"""
        <div class="cg-qc">
          <div class="head">✓ Control de calidad · Q</div>
          <div class="body"><b>Verificación:</b> {verification}</div>
          <ul>{items}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def callout(quote: str) -> None:
    st.markdown(f'<div class="cg-callout"><div class="q">“{quote}”</div></div>', unsafe_allow_html=True)


def caption(text: str) -> None:
    st.markdown(f'<div class="cg-caption">{text}</div>', unsafe_allow_html=True)


def figure_image(name: str, caption_text: str = "") -> None:
    """Incrusta una figura del pipeline como imagen embebida (sin rutas estáticas)."""
    path = FIGURES_DIR / name
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    caption_html = f"<figcaption>{caption_text}</figcaption>" if caption_text else ""
    st.markdown(
        f'<figure class="cg-figure"><img src="data:image/png;base64,{encoded}" '
        f'alt="{name}">{caption_html}</figure>',
        unsafe_allow_html=True,
    )


def data_table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> None:
    """Tabla HTML con el estilo del sitio (admite etiquetas dentro de celdas)."""
    aligns = aligns or ["left"] * len(headers)
    head = "".join(f'<th style="text-align:{a}">{h}</th>' for h, a in zip(headers, aligns))
    body = "".join(
        "<tr>" + "".join(f'<td style="text-align:{a}">{cell}</td>' for cell, a in zip(row, aligns)) + "</tr>"
        for row in rows
    )
    st.markdown(f'<div class="cg-table-wrap"><table class="cg-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)


def footer(version: str = "") -> None:
    suffix = f" · modelo {version}" if version else ""
    st.markdown(
        f"""
        <div class="cg-footer">
          <div><b>ChurnGuard</b> · Tecnologías Emergentes I · CRISP-ML(Q)</div>
          <div>Jordan Rolando Alvarez Romay{suffix}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
