"""Fase 2 · Preparación de los datos."""

from __future__ import annotations

import streamlit as st

from src.app.components.data import get_metadata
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
from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE, TEST_SIZE
from src.models.predictor import ChurnPredictor

metadata = get_metadata()
predictor = ChurnPredictor()

base_estimator = predictor.fitted_pipeline()
encoded_features = base_estimator.named_steps["prep"].get_feature_names_out()

section(
    "Fase 2 · Preparación de los datos",
    "Preparación de los datos",
    "Cada transformación responde a un problema concreto del dataset y se aplica dentro de un pipeline reproducible.",
)
spacer(18)

metric_grid(
    [
        {"label": "Valores faltantes", "value": "0", "hint": "11 vacíos originales tratados con una regla justificada", "tone": "good"},
        {"label": "Predictores finales", "value": f"{len(encoded_features)}", "hint": f"{len(NUMERIC_FEATURES)} numéricos + {len(CATEGORICAL_FEATURES)} categóricos codificados"},
        {"label": "Partición", "value": "80 / 20", "hint": f"{metadata['training']['train_rows']:,} entrenamiento · {metadata['training']['test_rows']:,} prueba".replace(",", " ")},
        {"label": "Semilla", "value": str(RANDOM_STATE), "hint": "Misma partición y mismos resultados en cada ejecución"},
    ],
    min_width=240,
)

spacer(26)
section(
    "Transformaciones aplicadas",
    "Qué se hizo con los datos y por qué",
    "Ninguna decisión de limpieza es arbitraria: cada fila de la tabla se puede comprobar en el código.",
)
spacer(12)

rows = [
    [
        "<code>TotalCharges</code> llegaba como texto con 11 celdas vacías",
        "Conversión a numérico y asignación de 0 cuando <code>tenure = 0</code>",
        "Las 11 filas tienen 0 meses de antigüedad: no han acumulado cargos. Imputar la mediana inventaría facturación.",
        "0 nulos · 11 valores en 0",
    ],
    [
        "<code>SeniorCitizen</code> codificada como 0/1",
        "Normalización a <code>No</code> / <code>Yes</code>",
        "Unifica el tratamiento con el resto de variables binarias y evita que el modelo la interprete como una magnitud.",
        "2 categorías",
    ],
    [
        "<code>Churn</code> como texto <code>Yes</code> / <code>No</code>",
        "Codificación binaria 1 / 0",
        "scikit-learn necesita una etiqueta numérica; se conserva la correspondencia Yes = 1.",
        "1 869 positivos",
    ],
    [
        "<code>customerID</code> único por cliente",
        "Exclusión del conjunto de entrada",
        "Identifica, no explica. Incluirlo permitiría memorizar clientes y arruinaría la capacidad de generalizar.",
        "19 predictores",
    ],
    [
        f"{len(CATEGORICAL_FEATURES)} variables categóricas",
        "One-Hot Encoding con <code>handle_unknown='ignore'</code>",
        "Los algoritmos no interpretan texto. <code>ignore</code> evita que la app falle si llega una categoría nueva.",
        f"{len(encoded_features) - len(NUMERIC_FEATURES)} columnas",
    ],
    [
        f"{len(NUMERIC_FEATURES)} variables numéricas",
        "Estandarización con <code>StandardScaler</code>",
        "La regresión logística pondera mejor variables en escalas comparables (meses vs. dólares).",
        "media 0 · desv. 1",
    ],
    [
        "Posibles vacíos en producción",
        "Imputación defensiva (mediana / moda) dentro del pipeline",
        "Un formulario o una integración futura puede enviar un campo vacío; el modelo no debe romperse.",
        "no usada en train",
    ],
    [
        "Partición de los datos",
        "80 % entrenamiento y 20 % prueba, estratificada",
        "Se reserva un quinto de los clientes para medir generalización y se mantiene la proporción de fugas.",
        f"{TEST_SIZE:.0%} · semilla {RANDOM_STATE}",
    ],
    [
        "Riesgo de fuga de información",
        "Pipeline ajustado solo con entrenamiento",
        "El escalador y el codificador nunca ven el conjunto de prueba; la app reutiliza el pipeline ya ajustado.",
        "verificado con tests",
    ],
]
data_table(
    ["Situación encontrada", "Transformación", "Justificación", "Evidencia"],
    rows,
    ["left", "left", "left", "left"],
)

spacer(14)
st.markdown(
    f"""
    <div class="cg-card">
      <h4>Variables derivadas: se probaron y se descartaron con evidencia</h4>
      <p style="font-size:13px">
        Se evaluaron cinco variables construidas (número de servicios, número de servicios de soporte,
        número de streaming, gasto mensual medio y cliente nuevo). La validación cruzada mostró una
        mejora de solo <b>+0,0025 de AUC</b> (0,8449 → 0,8474), dentro del ruido de la partición.
        Se descartaron para mantener un modelo simple, explicable y con variables que la empresa
        puede capturar directamente en su CRM.
      </p>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
        {pill("19 variables originales", "ok")}
        {pill("0 variables inventadas", "ok")}
        {pill("Decisión documentada", "info")}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

spacer(26)
left, right = st.columns([1.05, 0.95], gap="large")
with left:
    section(
        "Sin fuga de información",
        "El pipeline aprende solo del entrenamiento",
        "El preprocesamiento vive dentro del modelo: al guardarlo, la app aplica exactamente las mismas reglas.",
    )
    spacer(10)
    st.code(
        """from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

pipeline = Pipeline([
    ("prep", ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])),
    ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
])

pipeline.fit(X_train, y_train)   # test jamás participa
joblib.dump(pipeline, "models/churn_model.joblib")""",
        language="python",
    )
    caption(
        "El artefacto guardado contiene el codificador y el escalador ya ajustados: la web no "
        "recalcula medias ni categorías, solo transforma la fila nueva con lo aprendido."
    )
with right:
    figure_image(
        "particion_estratificada.png",
        "La proporción de abandono se conserva en entrenamiento (26,54 %) y prueba.",
    )

spacer(20)
quality_control(
    "Se verificó que no quedan datos faltantes y que la variable que se quiere predecir no se usa como entrada.",
    [
        "El conjunto limpio tiene <b>0 valores nulos</b> en las 20 columnas utilizadas.",
        "<b>Churn</b> no aparece entre las variables de entrada del modelo (verificado en los tests).",
        "La partición es estratificada y reproducible con <b>random_state = 42</b>.",
        "El pipeline se ajusta únicamente con entrenamiento y se serializa completo para producción.",
        "Las opciones de los formularios coinciden exactamente con las categorías vistas en el entrenamiento.",
    ],
)

footer(metadata["created_at"][:10])
