"""Inicio: necesidad, equipo y resumen de las seis fases."""

from __future__ import annotations

import streamlit as st

from src.app.components.data import get_metadata, get_metrics, pct
from src.app.components.ui import (
    callout,
    caption,
    footer,
    hero,
    metric_card,
    metric_grid,
    pill,
    section,
    spacer,
)

metrics = get_metrics()
metadata = get_metadata()

hero(
    "Proyecto final · Tecnologías Emergentes I",
    "ChurnGuard",
    (
        "Identificar, antes de que ocurra, qué clientes están a punto de abandonar el "
        "servicio de telecomunicaciones para asignar el presupuesto de retención a "
        "quien realmente lo necesita."
    ),
    chips=[
        "Metodología CRISP-ML(Q)",
        "7 043 clientes reales",
        f"AUC-ROC {metrics['test']['roc_auc']:.3f}",
        "Machine Learning en producción",
    ],
)

spacer(18)
metric_grid(
    [
        {"label": "Clientes analizados", "value": "7 043", "hint": "Dataset Telco Customer Churn · 19 variables"},
        {"label": "AUC-ROC", "value": f"{metrics['test']['roc_auc']:.3f}", "hint": "Criterio exigido: ≥ 0,820", "tone": "good"},
        {
            "label": "Fugas detectadas",
            "value": pct(metrics["test"]["recall_at_capacity"]),
            "hint": "Contactando solo al 30 % de mayor riesgo",
            "tone": "good",
        },
        {
            "label": "Mejora sobre el azar",
            "value": f"{metrics['test']['lift']:.2f}×",
            "hint": "Precisión frente a contactar al azar",
            "tone": "good",
        },
    ],
    min_width=240,
)

spacer(26)
section(
    "La necesidad",
    "Cada cliente que se va cuesta más que el descuento que lo retiene",
    "La empresa ofrece telecomunicaciones con contratos mensuales, anuales y bienales. "
    "El equipo de retención solo puede contactar a una parte de la base cada mes.",
)
spacer(10)
callout(
    "Si supiéramos de antemano quién está a punto de irse, el equipo de retención podría "
    "llamar primero a los clientes correctos y ofrecer el beneficio adecuado, en lugar de "
    "repartir descuentos sin criterio."
)
caption(
    "La decisión que apoya el sistema: a qué clientes contactar este mes, con qué prioridad "
    "y qué acción de retención ofrecer."
)

spacer(30)
section(
    "Recorrido del proyecto",
    "Seis fases, cada una con su control de calidad",
    "El sitio documenta el trabajo completo: del problema de negocio al modelo en producción.",
)
spacer(14)

phases = [
    ("01", "Problema y datos", "Decisión, criterio de éxito, origen y diccionario de las 21 variables.", "/problema-datos", "📊"),
    ("02", "Preparación", "Limpieza, codificación, escalado y partición sin fuga de información.", "/preparacion", "🧹"),
    ("03", "Modelo", "Comparación de algoritmos, calibración y parámetros reproducibles.", "/modelo", "⚙️"),
    ("04", "Evaluación", "Métricas sobre datos no vistos, matriz de confusión y coste esperado.", "/evaluacion", "✅"),
    ("05", "Probar el modelo", "Formulario real, probabilidad calibrada y recomendación accionable.", "/probar", "🎛️"),
    ("06", "Monitoreo", "Señales de deriva, umbrales de reentrenamiento y riesgos éticos.", "/monitoreo", "📡"),
]
cards = "".join(
    f'<a class="cg-phase" href="{path}" target="_self">'
    f'<div class="top"><div class="icon">{icon}</div><div class="num">FASE {number}</div></div>'
    f'<h4>{title}</h4><p>{body}</p><div class="go">Explorar fase →</div></a>'
    for number, title, body, path, icon in phases
)
st.markdown(f'<div class="cg-grid" style="--min:200px">{cards}</div>', unsafe_allow_html=True)

spacer(30)
section("Cómo funciona la demo", "Tres pasos, sin resultados simulados")
spacer(6)
steps = [
    ("1", "Elige un caso o introduce los datos", "Tres perfiles precargados con respuestas distintas o un formulario completo."),
    ("2", "El modelo calcula el riesgo", "La probabilidad proviene del artefacto entrenado, no de valores escritos en la web."),
    ("3", "Recibe una acción concreta", "Prioridad, oferta sugerida y los factores que explican la predicción."),
]
for number, title, text in steps:
    st.markdown(
        f"""
        <div class="cg-action">
          <div class="n">{number}</div>
          <div><div style="font-weight:700;font-size:13.5px;color:#0f172a">{title}</div>
          <div style="font-size:12.5px;color:#64748b;line-height:1.5">{text}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
spacer(8)
st.page_link("src/app/pages/probar.py", label="Probar el modelo ahora →", icon=":material/play_circle:")

spacer(30)
section("Ficha del proyecto", "Equipo y tecnología")
spacer(6)

train_rows = f"{metadata['training']['train_rows']:,}".replace(",", " ")
test_rows = f"{metadata['training']['test_rows']:,}".replace(",", " ")
st.markdown(
    f"""
    <div class="cg-card">
      <div style="display:flex;justify-content:space-between;gap:18px;flex-wrap:wrap">
        <div style="flex:1;min-width:240px">
          <h4 style="font-size:16px">Jordan Rolando Alvarez Romay</h4>
          <p style="margin-bottom:12px">Tecnologías Emergentes I · Unidad 4: Fundamentos de Machine Learning</p>
          <div style="display:flex;flex-wrap:wrap;gap:6px">
            {pill("Python 3.14", "neutral")}
            {pill("scikit-learn 1.9", "neutral")}
            {pill("Streamlit", "neutral")}
            {pill("pandas", "neutral")}
          </div>
        </div>
        <div style="flex:1;min-width:220px;font-size:12.2px;color:#64748b;line-height:1.8">
          <b style="color:#0f172a">Modelo:</b> {metadata['training']['selected_model']}<br>
          <b style="color:#0f172a">Calibración:</b> {metadata['training']['calibration']} ·
          <b style="color:#0f172a">semilla:</b> {metadata['training']['random_state']}<br>
          <b style="color:#0f172a">Entrenamiento:</b> {train_rows} clientes ·
          <b style="color:#0f172a">prueba:</b> {test_rows}
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

spacer(18)
metric_card(
    "Metodología",
    "CRISP-ML(Q)",
    "Seis fases documentadas, cada una con su verificación de calidad y evidencia ejecutable.",
)

footer(metadata["created_at"][:10])
