"""Fase 1 · Comprensión del negocio y de los datos."""

from __future__ import annotations

import pandas as pd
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
from src.config import DATA_DICTIONARY, SUCCESS_CRITERIA

metrics = get_metrics()
metadata = get_metadata()
test = metrics["test"]

section(
    "Fase 1 · Comprensión del negocio y de los datos",
    "Problema y datos",
    "Una decisión de negocio concreta, un criterio de éxito medible y un conjunto de datos público documentado.",
)
spacer(18)

left, right = st.columns([1.2, 1], gap="large")
with left:
    st.markdown(
        """
        <div class="cg-card">
          <div class="kicker" style="font-size:10.5px;font-weight:800;color:#0f766e;letter-spacing:.09em;text-transform:uppercase">
            La decisión que se apoya
          </div>
          <h3 style="font-size:20px;margin:8px 0 10px 0;letter-spacing:-.3px">
            ¿A qué clientes debe llamar el equipo de retención este mes?
          </h3>
          <p style="font-size:13.5px">
            La empresa pierde aproximadamente <b>1 de cada 4 clientes</b> y el equipo solo puede
            contactar al <b>30 % de la base</b>. Sin un criterio, los descuentos se reparten entre
            clientes que se iban a quedar igual. El modelo ordena a los clientes por riesgo y
            permite decidir tres cosas:
          </p>
          <ul style="font-size:13px;color:#475569;line-height:1.7;margin:12px 0 0 0;padding-left:18px">
            <li><b>Quién</b> entra en la lista de contacto del mes.</li>
            <li><b>Con qué prioridad</b> (alta, media o baja).</li>
            <li><b>Qué acción</b> ofrecer según los factores de riesgo del cliente.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        """
        <div class="cg-card">
          <div class="kicker" style="font-size:10.5px;font-weight:800;color:#0f766e;letter-spacing:.09em;text-transform:uppercase">
            Por qué importa
          </div>
          <p style="font-size:13.5px;margin-top:8px">
            El presupuesto de retención es limitado: cada beneficio cuesta <b>50 USD</b> y cada
            fuga evitable representa <b>600 USD</b> de margen anual. Contactar a la persona
            equivocada consume presupuesto sin evitar la pérdida; no contactar a la correcta
            deja ir al cliente.
          </p>
          <p style="font-size:13.5px">
            El sistema no sustituye la decisión: la <b>ordena</b> y la hace trazable. El agente de
            retención conserva la última palabra sobre la oferta.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

spacer(26)
section(
    "Criterio de éxito",
    "El objetivo se declaró antes de evaluar el modelo",
    "Un modelo útil para esta decisión debe superar los cuatro umbrales siguientes sobre datos no vistos.",
)
spacer(12)

rows = [
    [
        "AUC-ROC",
        f"≥ {SUCCESS_CRITERIA['min_roc_auc']:.3f}",
        f"{test['roc_auc']:.3f}",
        "Capacidad de ordenar clientes por riesgo",
        pill("Cumple", "ok") if test["roc_auc"] >= SUCCESS_CRITERIA["min_roc_auc"] else pill("No cumple", "bad"),
    ],
    [
        "Recall al 30 % de la base",
        f"≥ {pct(SUCCESS_CRITERIA['min_recall_at_capacity'], 0)}",
        pct(test["recall_at_capacity"]),
        "Fugas reales capturadas con la capacidad del equipo",
        pill("Cumple", "ok")
        if test["recall_at_capacity"] >= SUCCESS_CRITERIA["min_recall_at_capacity"]
        else pill("No cumple", "bad"),
    ],
    [
        "Precisión",
        f"≥ {pct(SUCCESS_CRITERIA['min_precision_at_capacity'], 0)}",
        pct(test["precision"]),
        "Clientes contactados que realmente iban a abandonar",
        pill("Cumple", "ok")
        if test["precision"] >= SUCCESS_CRITERIA["min_precision_at_capacity"]
        else pill("No cumple", "bad"),
    ],
    [
        "Lift",
        f"≥ {SUCCESS_CRITERIA['min_lift_at_capacity']:.1f}×",
        f"{test['lift']:.2f}×",
        "Mejora frente a contactar al azar",
        pill("Cumple", "ok") if test["lift"] >= SUCCESS_CRITERIA["min_lift_at_capacity"] else pill("No cumple", "bad"),
    ],
]
data_table(
    ["Métrica", "Umbral exigido", "Resultado real", "Qué mide", "Estado"],
    rows,
    ["left", "left", "left", "left", "center"],
)
caption(
    "Resultados calculados sobre el 20 % de clientes que nunca participó en el entrenamiento. "
    "El detalle completo aparece en la sección Evaluación."
)

spacer(26)
section(
    "El conjunto de datos",
    "Telco Customer Churn",
    "Publicado por IBM como conjunto de muestra y distribuido en Kaggle; se usa la copia oficial del repositorio de IBM.",
)
spacer(12)

cols = [
    {"label": "Filas", "value": "7 043", "hint": "Un registro por cliente"},
    {"label": "Columnas", "value": "21", "hint": "1 identificador, 19 predictores y la etiqueta"},
    {"label": "Clientes que abandonan", "value": "26.54 %", "hint": "1 869 de 7 043 · desbalance moderado"},
    {"label": "Nulos tras limpieza", "value": "0", "hint": "11 vacíos originales, todos justificados"},
]
metric_grid(cols, min_width=240)

spacer(14)
st.markdown(
    """
    <div class="cg-card">
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;align-items:flex-start">
        <div style="flex:1;min-width:280px">
          <h4 style="margin-bottom:6px">Origen y alcance</h4>
          <p style="font-size:13px">
            Empresa ficticia de telecomunicaciones de California. Cada fila describe los servicios
            contratados, la relación con la empresa y la facturación del último trimestre.
            La etiqueta <code>Churn</code> indica si el cliente abandonó el servicio.
          </p>
        </div>
        <div style="min-width:240px">
          <p style="font-size:12px;margin:0"><b style="color:#0f172a">Fuente</b><br>
          IBM / Kaggle · Telco Customer Churn</p>
          <p style="font-size:12px;margin:8px 0 0 0"><b style="color:#0f172a">Integridad</b><br>
          SHA-256 verificado en cada carga</p>
          <p style="font-size:12px;margin:8px 0 0 0"><b style="color:#0f172a">Uso</b><br>
          Académico · datos públicos y anonimizados</p>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
caption(
    "Los datos no contienen nombres, direcciones ni ningún identificador personal más allá de un "
    "código de cliente, que se excluye del modelo. El dataset es una muestra publicada con fines "
    "de análisis; los patrones son realistas, pero no corresponden a una empresa real en operación."
)

spacer(26)
section(
    "Diccionario de variables",
    "Qué significa cada columna",
    "Tabla completa de las 21 columnas originales, su tipo y el papel que juegan en el modelo.",
)
spacer(10)

dictionary = pd.DataFrame(
    DATA_DICTIONARY,
    columns=["Variable", "Significado", "Tipo", "Papel", "Valores / rango"],
)
st.dataframe(
    dictionary,
    hide_index=True,
    width="stretch",
    height=430,
    column_config={
        "Variable": st.column_config.TextColumn(width="small"),
        "Significado": st.column_config.TextColumn(width="large"),
        "Tipo": st.column_config.TextColumn(width="small"),
        "Papel": st.column_config.TextColumn(width="small"),
        "Valores / rango": st.column_config.TextColumn(width="medium"),
    },
)
caption("La variable objetivo es Churn. customerID se elimina: identifica pero no explica el abandono.")

spacer(26)
section(
    "Análisis exploratorio",
    "Los datos ya cuentan parte de la historia",
    "Antes de modelar se revisó el balance de clases y la relación entre abandono y variables clave.",
)
spacer(12)

left, right = st.columns(2, gap="large")
with left:
    figure_image("balance_clases.png", "Balance de clases: 26,54 % de clientes abandonan.")
with right:
    figure_image(
        "abandono_por_contrato.png",
        "El contrato mensual concentra la mayor tasa de abandono (42,7 %).",
    )
figure_image(
    "antiguedad_abandono.png",
    "El riesgo se concentra en los primeros meses de la relación: la antigüedad es la variable más importante del modelo.",
)

spacer(10)
quality_control(
    "Se verificó que los datos contienen la información necesaria para tomar la decisión planteada.",
    [
        "Las 19 variables de entrada cubren perfil, servicios, contrato y facturación: los tres frentes que explican una fuga.",
        "La etiqueta <b>Churn</b> está presente en el 100 % de los registros y tiene ambas clases (5 174 / 1 869).",
        "Tras la limpieza no quedan valores faltantes y el diccionario documenta las 21 columnas.",
        "El identificador del cliente se excluye para no introducir información sin capacidad predictiva.",
    ],
)

footer(metadata["created_at"][:10])
