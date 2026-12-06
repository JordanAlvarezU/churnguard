"""Explicabilidad: importancia global y contribuciones locales reales.

No se usan valores aproximados ni textos fijos: cada contribución se obtiene
re-ejecutando el modelo entrenado con una variable sustituida por su valor
típico (mediana en numéricas, moda en categóricas).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import FEATURES, RANDOM_STATE

LABELS = {
    "gender": "Género",
    "SeniorCitizen": "Adulto mayor",
    "Partner": "Tiene pareja",
    "Dependents": "Tiene dependientes",
    "tenure": "Antigüedad",
    "PhoneService": "Servicio telefónico",
    "MultipleLines": "Líneas múltiples",
    "InternetService": "Tipo de internet",
    "OnlineSecurity": "Seguridad en línea",
    "OnlineBackup": "Respaldo en línea",
    "DeviceProtection": "Protección de dispositivos",
    "TechSupport": "Soporte técnico",
    "StreamingTV": "TV en streaming",
    "StreamingMovies": "Películas en streaming",
    "Contract": "Tipo de contrato",
    "PaperlessBilling": "Facturación electrónica",
    "PaymentMethod": "Método de pago",
    "MonthlyCharges": "Cargo mensual",
    "TotalCharges": "Cargo acumulado",
}

PRETTY_VALUES = {
    "Yes": "Sí",
    "No": "No",
    "No phone service": "Sin servicio telefónico",
    "No internet service": "Sin internet",
    "Month-to-month": "Mensual",
    "One year": "Anual",
    "Two year": "Bienal",
    "Fiber optic": "Fibra óptica",
    "DSL": "DSL",
    "Electronic check": "Cheque electrónico",
    "Mailed check": "Cheque por correo",
    "Bank transfer (automatic)": "Transferencia automática",
    "Credit card (automatic)": "Tarjeta automática",
    "Female": "Femenino",
    "Male": "Masculino",
}


def feature_label(key: str) -> str:
    return LABELS.get(key, key)


def pretty_value(key: str, value) -> str:
    if key in {"tenure", "MonthlyCharges", "TotalCharges"}:
        return f"{float(value):,.2f}".replace(",", " ")
    return PRETTY_VALUES.get(str(value), str(value))


def training_baselines(frame: pd.DataFrame) -> dict:
    """Valores típicos del entrenamiento usados como referencia local."""
    baselines: dict[str, object] = {}
    for column in FEATURES:
        if column in {"tenure", "MonthlyCharges", "TotalCharges"}:
            baselines[column] = float(frame[column].median())
        else:
            baselines[column] = str(frame[column].mode(dropna=True).iloc[0])
    return baselines


def compute_global_importance(model, X_test: pd.DataFrame, y_test, n_repeats: int = 10) -> list[dict]:
    """Importancia por permutación medida sobre el conjunto de prueba."""
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rows = [
        {
            "feature": feature,
            "label": feature_label(feature),
            "importance": float(mean),
            "std": float(std),
        }
        for feature, mean, std in zip(FEATURES, result.importances_mean, result.importances_std)
    ]
    return sorted(rows, key=lambda item: item["importance"], reverse=True)


def local_contributions(model, row: pd.DataFrame, baselines: dict, top_k: int = 4) -> list[dict]:
    """Contribución de cada variable al riesgo del caso concreto.

    ``delta`` positivo indica que el valor del cliente eleva la probabilidad
    frente a su valor típico; negativo, que la reduce.
    """
    base_probability = float(model.predict_proba(row[FEATURES])[0, 1])
    contributions = []
    for column in FEATURES:
        counterfactual = row.copy()
        counterfactual.loc[:, column] = baselines[column]
        probability = float(model.predict_proba(counterfactual[FEATURES])[0, 1])
        contributions.append(
            {
                "feature": column,
                "label": feature_label(column),
                "value": row.iloc[0][column],
                "baseline": baselines[column],
                "delta": base_probability - probability,
            }
        )
    contributions.sort(key=lambda item: abs(item["delta"]), reverse=True)
    return [
        {**item, "delta": round(item["delta"], 4)}
        for item in contributions[:top_k]
        if abs(item["delta"]) > 1e-4
    ]


def probability(model, row: pd.DataFrame) -> float:
    """Probabilidad real de abandono según el modelo guardado."""
    return float(np.clip(model.predict_proba(row[FEATURES])[0, 1], 0.0, 1.0))
