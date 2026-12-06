"""Fase 4 · Evaluación."""

from __future__ import annotations

import streamlit as st

from src.app.components.data import get_metadata, get_metrics, num, pct
from src.app.components.ui import (
    caption,
    data_table,
    figure_image,
    footer,
    metric_grid,
    pill,
    quality_control,
    section,
    spacer,
)
from src.config import SUCCESS_CRITERIA

metrics = get_metrics()
metadata = get_metadata()
test = metrics["test"]
cost = test["cost_analysis"]

section(
    "Fase 4 · Evaluación",
    "Evaluación",
    "Todas las cifras de esta sección se calcularon sobre los 1 409 clientes que el modelo nunca vio durante el entrenamiento.",
)
spacer(18)

metric_grid(
    [
        {"label": "AUC-ROC", "value": f"{test['roc_auc']:.3f}", "hint": "Objetivo ≥ 0,820", "tone": "good"},
        {"label": "Recall @ 30 %", "value": pct(test["recall_at_capacity"]), "hint": "Objetivo ≥ 60 %", "tone": "good"},
        {"label": "Precisión", "value": pct(test["precision"]), "hint": "Objetivo ≥ 45 %", "tone": "good"},
        {"label": "Lift", "value": f"{test['lift']:.2f}×", "hint": "Objetivo ≥ 2,0×", "tone": "good"},
        {"label": "Brier", "value": f"{test['brier']:.3f}", "hint": "Más bajo es mejor"},
    ],
    min_width=160,
)

spacer(18)
st.markdown(
    f"""
    <div style="background:#ecfdf5;border:1px solid #a7f3d0;border-radius:14px;padding:16px 20px;display:flex;gap:12px;align-items:flex-start">
      <div style="font-size:20px">✅</div>
      <div>
        <div style="font-weight:800;color:#065f46;font-size:14px">Criterio de éxito cumplido</div>
        <div style="font-size:13px;color:#065f46;line-height:1.6;margin-top:3px">
          Contactando al 30 % de la base, el modelo detecta el <b>{pct(test["recall_at_capacity"])}</b> de las fugas,
          con una precisión de <b>{pct(test["precision"])}</b>: más del doble de acierto que llamar al azar.
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

spacer(26)
section(
    "Matriz de confusión",
    "Qué acierta y qué falla el modelo",
    f"Umbral operativo {test['threshold']:.3f} · {num(test['n'])} clientes de prueba · {num(test['positives'])} fugas reales.",
)
spacer(10)

left, right = st.columns([1.05, 1], gap="large")
with left:
    figure_image("matriz_confusion.png")
with right:
    c = test["confusion"]
    rows = [
        ["<b>Verdaderos positivos</b>", num(c["tp"]), "Se iban a ir y el modelo los detectó: reciben la oferta.", pill("Acierto", "ok")],
        ["<b>Verdaderos negativos</b>", num(c["tn"]), "Se quedan y no se les molesta con un descuento.", pill("Acierto", "ok")],
        ["Falsos positivos", num(c["fp"]), "Reciben una oferta innecesaria: cuesta 50 USD cada uno.", pill("Coste", "warn")],
        ["Falsos negativos", num(c["fn"]), "Se van sin contacto: se pierden 600 USD de margen cada uno.", pill("Coste", "bad")],
    ]
    data_table(["Resultado", "Clientes", "Lectura de negocio", ""], rows, ["left", "center", "left", "center"])
    caption(
        "El umbral se eligió para priorizar el recall: con presupuesto limitado, dejar ir a un cliente "
        "cuesta doce veces más que una oferta desperdiciada."
    )

spacer(26)
section(
    "Capacidad de discriminación",
    "Curvas ROC y precisión-recall",
    "Una curva ROC alta indica buen ordenamiento; la curva de precisión-recall es más informativa con clases desbalanceadas.",
)
spacer(10)
figure_image("curvas_roc_pr.png")
caption(
    f"PR-AUC = {test['pr_auc']:.3f} frente a una línea base de {test['prevalence']:.3f} (la tasa de abandono). "
    f"El área bajo la curva de precisión-recall duplica la del azar."
)

spacer(24)
left, right = st.columns(2, gap="large")
with left:
    figure_image("calibracion.png", "Las probabilidades siguen la diagonal: un 70 % significa aproximadamente 7 de cada 10 casos.")
with right:
    figure_image("distribucion_probabilidades.png", "Los clientes que abandonan se concentran en probabilidades altas; los que se quedan, en bajas.")

spacer(26)
section(
    "Cumplimiento del criterio",
    "Contraste con el objetivo declarado en la fase 1",
    "Los umbrales no se movieron después de ver los resultados.",
)
spacer(10)
rows = [
    [
        "AUC-ROC",
        f"≥ {SUCCESS_CRITERIA['min_roc_auc']:.3f}",
        f"{test['roc_auc']:.4f}",
        f"+{test['roc_auc'] - SUCCESS_CRITERIA['min_roc_auc']:.3f}",
        pill("Cumple", "ok"),
    ],
    [
        "Recall al 30 % de la base",
        f"≥ {pct(SUCCESS_CRITERIA['min_recall_at_capacity'], 0)}",
        pct(test["recall_at_capacity"]),
        f"+{(test['recall_at_capacity'] - SUCCESS_CRITERIA['min_recall_at_capacity']) * 100:.1f} p.p.",
        pill("Cumple", "ok"),
    ],
    [
        "Precisión",
        f"≥ {pct(SUCCESS_CRITERIA['min_precision_at_capacity'], 0)}",
        pct(test["precision"]),
        f"+{(test['precision'] - SUCCESS_CRITERIA['min_precision_at_capacity']) * 100:.1f} p.p.",
        pill("Cumple", "ok"),
    ],
    [
        "Lift",
        f"≥ {SUCCESS_CRITERIA['min_lift_at_capacity']:.1f}×",
        f"{test['lift']:.2f}×",
        f"+{test['lift'] - SUCCESS_CRITERIA['min_lift_at_capacity']:.2f}×",
        pill("Cumple", "ok"),
    ],
]
data_table(["Métrica", "Umbral", "Resultado", "Margen", "Estado"], rows, ["left", "left", "left", "center", "center"])

spacer(26)
section(
    "Impacto económico",
    "Cuánto vale usar el modelo",
    "Comparación del coste esperado de tres políticas, con los mismos supuestos para las tres.",
)
spacer(10)
metric_grid(
    [
        {"label": "No contactar a nadie", "value": f"$ {num(cost['do_nothing_usd'])}", "hint": f"{num(test['positives'])} fugas × 600 USD"},
        {"label": "Contactar a todos", "value": f"$ {num(cost['contact_all_usd'])}", "hint": f"{num(test['n'])} × 50 USD + fugas no evitadas"},
        {"label": "Política del modelo", "value": f"$ {num(cost['campaign_usd'])}", "hint": f"{num(cost['contacted'])} contactos priorizados", "tone": "good"},
        {"label": "Ahorro esperado", "value": f"$ {num(cost['savings_usd'])}", "hint": f"ROI {cost['roi']:.2f}× sobre el gasto", "tone": "good"},
    ],
    min_width=240,
)

caption(
    "Supuestos: cada oferta cuesta 50 USD y cada fuga evitada conserva 600 USD de margen anual. "
    "El cálculo es una estimación de negocio, no una garantía: mide el valor de ordenar la lista de contacto."
)

spacer(26)
section(
    "Limitaciones",
    "Lo que el modelo no puede hacer",
    "Un modelo honesto reconoce sus límites; estos condicionan cómo debe usarse.",
)
spacer(10)
st.markdown(
    f"""
    <div class="cg-card">
      <ul style="font-size:13px;color:#475569;line-height:1.75;margin:0;padding-left:18px">
        <li><b>Datos de muestra:</b> el dataset de IBM describe una empresa ficticia; los patrones son
        realistas, pero no sustituyen una validación con datos operativos.</li>
        <li><b>Predicción, no causalidad:</b> que el contrato mensual aparezca como factor de riesgo no
        demuestra que cambiarlo retenga al cliente. La oferta debe validarse con experimentos.</li>
        <li><b>Umbral sensible al contexto:</b> depende de la capacidad del {metadata['thresholds']['capacity']:.0%}
        y de costes supuestos (50 / 600 USD). Si cambia el presupuesto, debe revisarse.</li>
        <li><b>Falsos positivos:</b> {num(c['fp'])} clientes recibirían una oferta innecesaria; el coste
        asumido es de {num(c['fp'] * 50)} USD en la muestra de prueba.</li>
        <li><b>Variables ausentes:</b> no hay información de competidores, satisfacción, motivos de baja
        ni calidad de red. El modelo solo ve lo que el CRM registra.</li>
        <li><b>Equidad:</b> el modelo usa género y condición de adulto mayor; conviene auditar el trato
        por subgrupos antes de usarlo para decisiones con impacto económico.</li>
      </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

spacer(20)
quality_control(
    "El modelo se evaluó con datos que no se usaron en el entrenamiento y la conclusión se contrastó con el criterio de éxito.",
    [
        "Las métricas provienen de <b>1 409 clientes reservados</b> antes del entrenamiento, nunca vistos por el modelo.",
        "Se incluye <b>matriz de confusión</b>, curvas ROC/precisión-recall, calibración y distribución de probabilidades.",
        "Los cuatro umbrales declarados en la fase 1 se cumplen; el margen queda documentado.",
        "El análisis de coste usa exactamente el mismo umbral y las mismas predicciones que la matriz de confusión.",
    ],
)

footer(metadata["created_at"][:10])
