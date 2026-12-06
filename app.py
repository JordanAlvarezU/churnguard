"""ChurnGuard · entrada de la aplicación Streamlit."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json  # noqa: E402

import streamlit as st  # noqa: E402

from src.app.components.ui import inject_css  # noqa: E402

METRICS = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
TEST = METRICS["test"]

st.set_page_config(
    page_title="ChurnGuard · Retención de clientes con Machine Learning",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()
st.logo(str(ROOT / "assets" / "logo.svg"), size="large")

with st.sidebar:
    st.markdown(
        f"""
        <div class="cg-side-card">
          <div class="t">Modelo en producción</div>
          <div class="v">Regresión logística calibrada<br>
          AUC {TEST['roc_auc']:.3f} · recall {TEST['recall_at_capacity'] * 100:.1f} % al 30 % de la base</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

pages = {
    "": [
        st.Page("src/app/pages/inicio.py", title="Inicio", icon=":material/home:", default=True),
    ],
    "Fases CRISP-ML(Q)": [
        st.Page("src/app/pages/problema_datos.py", title="Problema y datos", icon=":material/analytics:", url_path="problema-datos"),
        st.Page("src/app/pages/preparacion.py", title="Preparación", icon=":material/tune:", url_path="preparacion"),
        st.Page("src/app/pages/modelo.py", title="Modelo", icon=":material/memory:", url_path="modelo"),
        st.Page("src/app/pages/evaluacion.py", title="Evaluación", icon=":material/fact_check:", url_path="evaluacion"),
        st.Page("src/app/pages/probar.py", title="Probar el modelo", icon=":material/play_circle:", url_path="probar"),
        st.Page("src/app/pages/monitoreo.py", title="Monitoreo", icon=":material/monitoring:", url_path="monitoreo"),
    ],
}

navigation = st.navigation(pages, position="sidebar")
navigation.run()
