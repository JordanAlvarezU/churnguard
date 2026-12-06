"""Fase 3 · Modelado."""

from __future__ import annotations

import streamlit as st

from src.app.components.data import get_metadata, get_metrics, pct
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
from src.config import RETENTION_CAPACITY

metrics = get_metrics()
metadata = get_metadata()
training = metadata["training"]
thresholds = metadata["thresholds"]
comparison = metrics["cv_comparison"]

section(
    "Fase 3 · Modelado",
    "Modelo",
    "Tres algoritmos compitieron con la misma partición; se eligió el de mejor equilibrio entre discriminación, calibración y simplicidad.",
)
spacer(18)

left, right = st.columns([1.25, 0.95], gap="large")
with left:
    st.markdown(
        f"""
        <div class="cg-card">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
            <h3 style="font-size:20px;margin:0;letter-spacing:-.3px">Regresión logística calibrada</h3>
            {pill("Modelo en producción", "ok")}
          </div>
          <p style="font-size:13.5px">
            Un modelo lineal sobre las 46 columnas codificadas. Se eligió porque <b>ganó la validación
            cruzada</b> (AUC 0,846 frente a 0,845 del Random Forest y 0,844 del Gradient Boosting),
            porque sus probabilidades son <b>calibradas con regresión isotónica</b> y porque cada
            coeficiente puede auditarse.
          </p>
          <p style="font-size:13.5px">
            Con 5 634 clientes de entrenamiento, un ensamble más complejo no aporta precisión
            adicional, pero sí dificulta explicar por qué se recomienda llamar a un cliente concreto.
            En producción la inferencia tarda milisegundos y no requiere GPU.
          </p>
          <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:12px">
            {pill("class_weight = balanced", "info")}
            {pill("Calibración isotónica", "info")}
            {pill("random_state = 42", "info")}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        f"""
        <div class="cg-card">
          <h4>Parámetros principales</h4>
          <table style="width:100%;font-size:12.5px;border-collapse:collapse;margin-top:6px">
            <tr><td style="padding:6px 0;color:#64748b">Algoritmo</td><td style="text-align:right;font-weight:600">LogisticRegression</td></tr>
            <tr><td style="padding:6px 0;color:#64748b">Regularización</td><td style="text-align:right;font-weight:600">L2 · C = 1,0</td></tr>
            <tr><td style="padding:6px 0;color:#64748b">Solver</td><td style="text-align:right;font-weight:600">lbfgs</td></tr>
            <tr><td style="padding:6px 0;color:#64748b">Iteraciones máximas</td><td style="text-align:right;font-weight:600">3 000</td></tr>
            <tr><td style="padding:6px 0;color:#64748b">Desbalance</td><td style="text-align:right;font-weight:600">balanced</td></tr>
            <tr><td style="padding:6px 0;color:#64748b">Semilla</td><td style="text-align:right;font-weight:600">42</td></tr>
            <tr><td style="padding:6px 0;color:#64748b">Calibración</td><td style="text-align:right;font-weight:600">isotónica · 5 folds</td></tr>
            <tr><td style="padding:6px 0;color:#64748b">Columnas de entrada</td><td style="text-align:right;font-weight:600">46</td></tr>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

spacer(26)
section(
    "Selección del algoritmo",
    "Comparación en validación cruzada estratificada",
    "Cinco particiones sobre el conjunto de entrenamiento. La métrica principal fue AUC-ROC; el recall se mide al 30 % de capacidad.",
)
spacer(12)

rows = []
for name, values in comparison.items():
    selected = name == metrics["selected_model"]
    rows.append(
        [
            f"<b>{name}</b>" + (" " + pill("Seleccionado", "ok") if selected else ""),
            f"{values['roc_auc']:.4f}",
            f"{values['pr_auc']:.4f}",
            pct(values["recall_at_capacity"]),
            f"{values['brier_oof']:.4f}",
        ]
    )
data_table(
    ["Modelo", "AUC-ROC (media)", "PR-AUC", f"Recall @ {RETENTION_CAPACITY:.0%}", "Brier (sin calibrar)"],
    rows,
    ["left", "center", "center", "center", "center"],
)
caption(
    "La diferencia de AUC entre los tres modelos es de 0,0025: todos son competitivos. La decisión "
    "final prioriza calibración y explicabilidad, no solo la métrica de ordenación."
)

spacer(20)
metric_grid(
    [
        {
            "label": "Brier sin calibrar",
            "value": f"{metrics['calibration']['brier_uncalibrated']:.4f}",
            "hint": "Error cuadrático de las probabilidades originales",
        },
        {
            "label": "Brier calibrado",
            "value": f"{metrics['calibration']['brier_calibrated']:.4f}",
            "hint": "Mejora de 18 % al aplicar regresión isotónica",
            "tone": "good",
        },
        {
            "label": "Umbral operativo",
            "value": f"{thresholds['operating']:.3f}",
            "hint": f"Equivale a contactar al {RETENTION_CAPACITY:.0%} de mayor riesgo",
        },
    ]
)

spacer(14)
st.markdown(
    f"""
    <div class="cg-card">
      <h4>Cómo se decide el umbral (no es un 0,5 arbitrario)</h4>
      <p style="font-size:13px">
        El equipo de retención solo puede atender al <b>{RETENTION_CAPACITY:.0%}</b> de la base cada mes.
        Por eso el umbral operativo se fija en el <b>percentil {round((1 - RETENTION_CAPACITY) * 100)}</b>
        de la distribución de riesgo calculada <i>fuera de muestra</i> durante el entrenamiento:
        <b>{thresholds['operating']:.3f}</b>. El nivel <b>alto</b> corresponde al 15 % superior:
        <b>{thresholds['high']:.3f}</b>. Ambos valores se guardan junto al modelo y rigen la app.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

spacer(26)
section(
    "Interpretación",
    "Qué variables mueven el riesgo",
    "Importancia por permutación sobre el conjunto de prueba: cuánto cae el AUC si se rompe la información de una variable.",
)
spacer(10)
figure_image("importancia_variables.png")
caption(
    "La antigüedad domina el modelo (caída de 0,155 de AUC), seguida del tipo de contrato, el tipo de "
    "internet y el cargo mensual. Es una relación predictiva, no causal: el modelo no demuestra que "
    "un contrato mensual cause la fuga."
)

spacer(20)
section(
    "Reproducibilidad y trazabilidad",
    "El mismo comando produce el mismo modelo",
    "Todo el entrenamiento está versionado y sus parámetros quedan registrados junto al artefacto.",
)
spacer(10)
st.code("python -m src.models.train && python -m src.models.evaluate", language="bash")
metric_grid(
    [
        {"label": "Semilla", "value": str(training["random_state"]), "hint": "Partición, modelos y calibración"},
        {"label": "scikit-learn", "value": metadata["versions"]["scikit_learn"], "hint": f"Python {metadata['versions']['python']}"},
        {"label": "Dataset", "value": "SHA-256", "hint": f"{metadata['dataset']['sha256'][:16]}… verificado"},
    ],
    min_width=240,
)
caption(
    f"Artefactos: <code>models/churn_model.joblib</code>, <code>models/model_metadata.json</code> y "
    f"<code>models/metrics.json</code>. Entrenado el {metadata['created_at'][:10]} con "
    f"{training['train_rows']:,} clientes.".replace(",", " ")
)

spacer(20)
quality_control(
    "Se fijó la semilla aleatoria (random_state) para que el entrenamiento produzca siempre el mismo resultado.",
    [
        "La semilla <b>42</b> se usa en la partición, en los tres modelos, en la calibración y en la importancia por permutación.",
        "Los hiperparámetros y las versiones de las librerías quedan registrados en <code>model_metadata.json</code>.",
        "El modelo se guarda completo (preprocesamiento + clasificador calibrado) en un único artefacto.",
        "Al reejecutar el comando de entrenamiento se obtienen las mismas métricas y los mismos umbrales.",
    ],
)

footer(metadata["created_at"][:10])
