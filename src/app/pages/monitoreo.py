"""Fase 6 · Monitoreo y mantenimiento."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.app.components.data import get_metadata, get_metrics, pct
from src.app.components.ui import (
    card_grid,
    caption,
    data_table,
    footer,
    pill,
    quality_control,
    section,
    spacer,
)
from src.config import TRAIN_PATH

metadata = get_metadata()
metrics = get_metrics()
test = metrics["test"]


@st.cache_data(show_spinner=False)
def load_training_data() -> pd.DataFrame:
    return pd.read_csv(TRAIN_PATH)


section(
    "Fase 6 · Monitoreo y mantenimiento",
    "Monitoreo",
    "Un modelo es una foto del pasado. Esta sección define qué vigilar, cuándo reentrenar y qué riesgos deben gobernarse.",
)
spacer(18)

card_grid(
    [
        {
            "icon": "📉",
            "title": "Qué puede cambiar",
            "body": "La mezcla de contratos, los precios, la competencia y el perfil de los clientes. Un cambio en la distribución de entrada puede degradar las predicciones sin que el código cambie.",
        },
        {
            "icon": "🚨",
            "title": "Cuándo reentrenar",
            "body": "Si la deriva supera el umbral, si el AUC cae por debajo de 0,78 o si el recall al 30 % baja del 55 % durante dos meses consecutivos. También ante un cambio de estrategia comercial.",
        },
        {
            "icon": "⚖️",
            "title": "Riesgo ético",
            "body": "El modelo no debe usarse para negar servicio ni para manipular. Prioriza contactos comerciales; la decisión y la oferta final quedan en manos de una persona.",
        },
    ]
)

spacer(26)
section(
    "Indicadores de vigilancia",
    "Qué se mide cada mes y qué valor dispara una acción",
    "Los umbrales se definieron antes de la puesta en marcha para evitar decisiones reactivas.",
)
spacer(10)

rows = [
    [
        "PSI de <code>MonthlyCharges</code>",
        "Distribución de entrenamiento",
        "PSI &gt; 0,25",
        "Revisar precios y reentrenar si persiste dos meses",
        pill("Deriva de datos", "warn"),
    ],
    [
        "PSI de <code>tenure</code>",
        "Distribución de entrenamiento",
        "PSI &gt; 0,25",
        "Investigar captación y cancelaciones tempranas",
        pill("Deriva de datos", "warn"),
    ],
    [
        "Mezcla de contratos",
        "42,7 % mensual / 33,4 % anual / 23,9 % bienal",
        "± 5 p.p. en el contrato mensual",
        "Revisar la campaña de migración a contrato anual",
        pill("Deriva de datos", "warn"),
    ],
    [
        "Tasa real de abandono",
        "26,54 % (histórico)",
        "± 5 p.p. sostenidos",
        "Actualizar etiquetas y evaluar reentrenamiento",
        pill("Deriva de etiqueta", "warn"),
    ],
    [
        "AUC-ROC en producción",
        f"{test['roc_auc']:.3f}",
        "&lt; 0,78",
        "Reentrenar y comparar contra el modelo vigente",
        pill("Desempeño", "bad"),
    ],
    [
        "Recall al 30 % de la base",
        f"{pct(test['recall_at_capacity'])}",
        "&lt; 55 %",
        "Reentrenar o revisar el umbral operativo",
        pill("Desempeño", "bad"),
    ],
    [
        "Brier score",
        f"{test['brier']:.3f}",
        "&gt; 0,18",
        "Recalibrar las probabilidades (isotónica)",
        pill("Calibración", "warn"),
    ],
    [
        "Clientes sobre el umbral",
        f"{pct(test['flag_rate'])}",
        "&gt; 40 % o &lt; 20 %",
        "Revisar capacidad del equipo y umbral",
        pill("Operación", "info"),
    ],
    [
        "Tasa de aceptación de la oferta",
        "Sin línea base aún",
        "Caída &gt; 10 p.p. frente al trimestre anterior",
        "Revisar la efectividad de la acción recomendada",
        pill("Negocio", "info"),
    ],
]
data_table(
    ["Indicador", "Línea base", "Umbral de alerta", "Acción", "Tipo"],
    rows,
    ["left", "left", "left", "left", "center"],
)
caption(
    "PSI (Population Stability Index) compara la distribución actual con la de entrenamiento: "
    "por debajo de 0,10 se considera estable; entre 0,10 y 0,25, vigilancia; por encima de 0,25, cambio relevante."
)

spacer(26)
section(
    "Distribuciones de referencia",
    "La foto que se comparará con producción",
    "Estas distribuciones del conjunto de entrenamiento son la base para calcular la deriva de las variables clave.",
)
spacer(10)

train = load_training_data()
left, right = st.columns(2, gap="large")
with left:
    charges_fig = px.histogram(
        train,
        x="MonthlyCharges",
        nbins=38,
        color_discrete_sequence=["#0f766e"],
        labels={"MonthlyCharges": "Cargo mensual (USD)", "count": "Clientes"},
        title="Cargo mensual · entrenamiento",
    )
    charges_fig.update_layout(
        height=300,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        bargap=0.06,
        font={"family": "Inter, sans-serif", "size": 11},
        title_font={"size": 13},
    )
    charges_fig.update_yaxes(gridcolor="#eef2f7")
    st.plotly_chart(charges_fig, use_container_width=True, config={"displayModeBar": False})
with right:
    contract_counts = train["Contract"].value_counts().rename(
        index={"Month-to-month": "Mensual", "One year": "Anual", "Two year": "Bienal"}
    )
    contract_fig = px.bar(
        x=contract_counts.index,
        y=contract_counts.values,
        color=contract_counts.index,
        color_discrete_sequence=["#dc2626", "#f59e0b", "#0f766e"],
        labels={"x": "Tipo de contrato", "y": "Clientes"},
        title="Mezcla de contratos · entrenamiento",
    )
    contract_fig.update_layout(
        height=300,
        showlegend=False,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "size": 11},
        title_font={"size": 13},
    )
    contract_fig.update_yaxes(gridcolor="#eef2f7")
    st.plotly_chart(contract_fig, use_container_width=True, config={"displayModeBar": False})

spacer(20)
section(
    "Protocolo de reentrenamiento",
    "Qué ocurre cuando se dispara una alerta",
    "El procedimiento es el mismo que produjo el modelo actual, para que las comparaciones sean válidas.",
)
spacer(10)
steps = [
    ("1", "Congelar y comparar", "Se evalúa el modelo vigente con los datos nuevos y se guarda la evidencia de la caída."),
    ("2", "Reentrenar con la misma receta", "Se reutiliza el pipeline, la semilla 42 y la partición estratificada; se añaden los datos recientes."),
    ("3", "Validar contra el modelo actual", "El nuevo modelo solo reemplaza al anterior si mejora AUC y recall al 30 % sin empeorar la calibración."),
    ("4", "Desplegar y vigilar", "Se publica la nueva versión, se conserva la anterior durante 30 días y se monitoriza la aceptación de ofertas."),
]
for number, title, text in steps:
    st.markdown(
        f"""
        <div class="cg-action">
          <div class="n">{number}</div>
          <div><div style="font-weight:700;font-size:13.5px;color:#0f172a">{title}</div>
          <div style="font-size:12.5px;color:#64748b;line-height:1.55">{text}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
caption(
    "Periodicidad mínima: revisión mensual de indicadores y reentrenamiento trimestral aunque no haya alertas. "
    "Cada versión queda registrada con su fecha, métricas y hash del dataset."
)

spacer(26)
section(
    "Riesgos éticos y de mal uso",
    "Lo que el sistema no debe hacer",
    "La probabilidad de abandono es información sensible para el cliente: su uso debe estar gobernado.",
)
spacer(10)
st.markdown(
    """
    <div class="cg-card">
      <ul style="font-size:13px;color:#475569;line-height:1.8;margin:0;padding-left:18px">
        <li><b>Uso punitivo:</b> nunca usar el riesgo para negar servicio, subir precios o degradar la atención.
        El modelo prioriza una acción de retención, no clasifica personas.</li>
        <li><b>Discriminación:</b> el modelo usa género y condición de adulto mayor. Antes de operar debe
        auditarse la tasa de contacto y de oferta por subgrupo para detectar trato desigual.</li>
        <li><b>Manipulación:</b> la oferta debe ser un beneficio real y transparente; no se deben usar
        mensajes de miedo ni ocultar condiciones.</li>
        <li><b>Privacidad:</b> el modelo no usa nombres, direcciones ni datos de pago; solo un código de
        cliente que se excluye del entrenamiento. Los registros de decisiones deben anonimizarse.</li>
        <li><b>Automatización excesiva:</b> ninguna oferta económica se envía sin revisión humana;
        el agente puede corregir la recomendación y debe registrar el motivo.</li>
        <li><b>Sesgo histórico:</b> si la empresa retuvo mejor a ciertos clientes, el modelo aprende ese
        patrón. La evaluación por subgrupos es obligatoria antes de cada reentrenamiento.</li>
      </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

spacer(20)
section(
    "Registro de versiones",
    "Trazabilidad del modelo en producción",
    "Cada cambio de modelo debe poder auditarse meses después.",
)
spacer(10)
rows = [
    [
        "v1.0",
        metadata["created_at"][:10],
        f"{metadata['training']['train_rows']:,} clientes".replace(",", " "),
        f"{test['roc_auc']:.3f}",
        f"{pct(test['recall_at_capacity'])}",
        pill("En producción", "ok"),
    ]
]
data_table(
    ["Versión", "Fecha", "Datos de entrenamiento", "AUC", "Recall @ 30 %", "Estado"],
    rows,
    ["left", "left", "left", "center", "center", "center"],
)
caption(
    f"Modelo: {metadata['training']['selected_model']} · calibración {metadata['training']['calibration']} · "
    f"semilla {metadata['training']['random_state']} · scikit-learn {metadata['versions']['scikit_learn']}."
)

spacer(20)
quality_control(
    "Se definió el indicador que se vigilará y el valor a partir del cual se reentrenaría el modelo.",
    [
        "Nueve indicadores con línea base, umbral numérico y acción asociada.",
        "Reentrenamiento obligatorio si <b>AUC &lt; 0,78</b> o <b>recall &lt; 55 %</b> durante dos meses.",
        "Deriva de variables medida con <b>PSI &gt; 0,25</b> sobre las distribuciones de entrenamiento.",
        "Riesgos éticos documentados con reglas de uso y revisión humana obligatoria de la oferta.",
    ],
)

footer(metadata["created_at"][:10])
