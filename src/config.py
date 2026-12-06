"""Configuración central del proyecto ChurnGuard.

Un único origen de verdad para rutas, variables, supuestos de negocio y
parámetros del modelo. La app y los scripts de entrenamiento importan este
módulo, de modo que ambos usan exactamente las mismas reglas.
"""

from pathlib import Path

# ---------------------------------------------------------------- Rutas
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

RAW_PATH = RAW_DIR / "Telco-Customer-Churn.csv"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"
TEST_SCORED_PATH = PROCESSED_DIR / "test_scored.csv"

MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATASET_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

# ---------------------------------------------------------------- Datos
TARGET = "Churn"
ID_COLUMN = "customerID"
POSITIVE_LABEL = "Yes"          # clase positiva = abandona
TARGET_MAP = {"No": 0, "Yes": 1}

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------- Modelado
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Capacidad operativa del equipo de retención: puede contactar al 30 % de la
# base cada mes. El umbral se fija con esa restricción, no con un valor
# arbitrario.
RETENTION_CAPACITY = 0.30

# Supuestos económicos (USD) usados solo para el análisis de coste.
COST_FALSE_POSITIVE = 50.0     # coste del beneficio de retención ofrecido
COST_FALSE_NEGATIVE = 600.0    # margen de 12 meses que se pierde con la fuga

# ---------------------------------------------------------------- Criterio de éxito
SUCCESS_CRITERIA = {
    "min_roc_auc": 0.82,
    "min_recall_at_capacity": 0.60,
    "min_precision_at_capacity": 0.45,
    "min_lift_at_capacity": 2.0,
}

# ---------------------------------------------------------------- Especificación de variables
# Usada por la app para generar formularios y validar entradas.
FEATURE_SPECS = [
    {
        "key": "gender", "label": "Género", "type": "select", "group": "Perfil",
        "options": ["Female", "Male"], "default": "Female",
        "help": "Género declarado por el cliente.",
    },
    {
        "key": "SeniorCitizen", "label": "¿Adulto mayor (65+)?", "type": "select",
        "group": "Perfil", "options": ["No", "Yes"], "default": "No",
        "help": "La base original codifica 1 = adulto mayor. Se normaliza a Yes/No.",
    },
    {
        "key": "Partner", "label": "¿Tiene pareja?", "type": "select", "group": "Perfil",
        "options": ["No", "Yes"], "default": "No", "help": "Indicador de convivencia.",
    },
    {
        "key": "Dependents", "label": "¿Tiene dependientes?", "type": "select",
        "group": "Perfil", "options": ["No", "Yes"], "default": "No",
        "help": "Personas que dependen económicamente del cliente.",
    },
    {
        "key": "tenure", "label": "Antigüedad (meses)", "type": "number", "group": "Relación",
        "min": 0, "max": 72, "step": 1, "default": 12,
        "help": "Meses que lleva el cliente con la empresa (0 a 72).",
    },
    {
        "key": "Contract", "label": "Tipo de contrato", "type": "select", "group": "Relación",
        "options": ["Month-to-month", "One year", "Two year"], "default": "Month-to-month",
        "help": "Duración comprometida del contrato.",
    },
    {
        "key": "PaperlessBilling", "label": "¿Facturación electrónica?", "type": "select",
        "group": "Relación", "options": ["No", "Yes"], "default": "Yes",
        "help": "Recibe la factura por correo electrónico.",
    },
    {
        "key": "PaymentMethod", "label": "Método de pago", "type": "select", "group": "Relación",
        "options": [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)",
        ],
        "default": "Electronic check", "help": "Forma habitual de pago.",
    },
    {
        "key": "PhoneService", "label": "¿Servicio telefónico?", "type": "select",
        "group": "Servicios", "options": ["No", "Yes"], "default": "Yes",
        "help": "Tiene línea telefónica contratada.",
    },
    {
        "key": "MultipleLines", "label": "Líneas múltiples", "type": "select",
        "group": "Servicios", "options": ["No", "Yes", "No phone service"], "default": "No",
        "help": "Varias líneas en el mismo servicio telefónico.",
    },
    {
        "key": "InternetService", "label": "Tipo de internet", "type": "select",
        "group": "Servicios", "options": ["DSL", "Fiber optic", "No"], "default": "Fiber optic",
        "help": "Tecnología del servicio de internet.",
    },
    {
        "key": "OnlineSecurity", "label": "Seguridad en línea", "type": "select",
        "group": "Servicios", "options": ["No", "Yes", "No internet service"], "default": "No",
        "help": "Servicio de seguridad incluido.",
    },
    {
        "key": "OnlineBackup", "label": "Respaldo en línea", "type": "select",
        "group": "Servicios", "options": ["No", "Yes", "No internet service"], "default": "No",
        "help": "Servicio de copia de seguridad en la nube.",
    },
    {
        "key": "DeviceProtection", "label": "Protección de dispositivos", "type": "select",
        "group": "Servicios", "options": ["No", "Yes", "No internet service"], "default": "No",
        "help": "Seguro/protección del equipo del cliente.",
    },
    {
        "key": "TechSupport", "label": "Soporte técnico", "type": "select",
        "group": "Servicios", "options": ["No", "Yes", "No internet service"], "default": "No",
        "help": "Soporte técnico contratado.",
    },
    {
        "key": "StreamingTV", "label": "TV en streaming", "type": "select",
        "group": "Servicios", "options": ["No", "Yes", "No internet service"], "default": "No",
        "help": "Servicio de televisión por streaming.",
    },
    {
        "key": "StreamingMovies", "label": "Películas en streaming", "type": "select",
        "group": "Servicios", "options": ["No", "Yes", "No internet service"], "default": "No",
        "help": "Servicio de películas por streaming.",
    },
    {
        "key": "MonthlyCharges", "label": "Cargo mensual (USD)", "type": "number",
        "group": "Facturación", "min": 18.0, "max": 120.0, "step": 0.05, "default": 70.0,
        "help": "Importe facturado cada mes (18,25 a 118,75 en los datos).",
    },
    {
        "key": "TotalCharges", "label": "Cargo total acumulado (USD)", "type": "number",
        "group": "Facturación", "min": 0.0, "max": 9000.0, "step": 1.0, "default": 840.0,
        "help": "Facturación acumulada durante toda la relación.",
    },
]

FEATURE_GROUPS = {
    "Perfil": "Datos demográficos",
    "Relación": "Vínculo y facturación",
    "Servicios": "Servicios contratados",
    "Facturación": "Consumo y facturación",
}

# Diccionario de datos para la sección "Problema y datos".
DATA_DICTIONARY = [
    ("customerID", "Identificador único del cliente", "Texto", "Identificador", "Se excluye del modelo"),
    ("gender", "Género del cliente", "Categórica", "Entrada", "Female / Male"),
    ("SeniorCitizen", "Cliente adulto mayor (65+)", "Categórica binaria", "Entrada", "0 = No, 1 = Sí"),
    ("Partner", "Tiene pareja", "Categórica", "Entrada", "Yes / No"),
    ("Dependents", "Tiene personas dependientes", "Categórica", "Entrada", "Yes / No"),
    ("tenure", "Meses de permanencia", "Numérica", "Entrada", "0 – 72"),
    ("PhoneService", "Tiene servicio telefónico", "Categórica", "Entrada", "Yes / No"),
    ("MultipleLines", "Tiene varias líneas", "Categórica", "Entrada", "Yes / No / No phone service"),
    ("InternetService", "Tipo de internet contratado", "Categórica", "Entrada", "DSL / Fiber optic / No"),
    ("OnlineSecurity", "Tiene seguridad en línea", "Categórica", "Entrada", "Yes / No / No internet service"),
    ("OnlineBackup", "Tiene respaldo en línea", "Categórica", "Entrada", "Yes / No / No internet service"),
    ("DeviceProtection", "Tiene protección de dispositivos", "Categórica", "Entrada", "Yes / No / No internet service"),
    ("TechSupport", "Tiene soporte técnico", "Categórica", "Entrada", "Yes / No / No internet service"),
    ("StreamingTV", "Tiene TV por streaming", "Categórica", "Entrada", "Yes / No / No internet service"),
    ("StreamingMovies", "Tiene películas por streaming", "Categórica", "Entrada", "Yes / No / No internet service"),
    ("Contract", "Tipo de contrato", "Categórica", "Entrada", "Month-to-month / One year / Two year"),
    ("PaperlessBilling", "Facturación electrónica", "Categórica", "Entrada", "Yes / No"),
    ("PaymentMethod", "Método de pago", "Categórica", "Entrada", "4 categorías"),
    ("MonthlyCharges", "Cargo mensual facturado (USD)", "Numérica", "Entrada", "18,25 – 118,75"),
    ("TotalCharges", "Cargo acumulado (USD)", "Numérica", "Entrada", "18,80 – 8 684,80"),
    ("Churn", "El cliente abandonó el servicio", "Categórica binaria", "Objetivo", "Yes / No (26,54 % Yes)"),
]
