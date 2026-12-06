"""Servicio de inferencia: única puerta de entrada al modelo entrenado.

La app y las pruebas usan este servicio, de modo que la preparación de datos,
el umbral, la explicación y la recomendación son idénticas en todos los
entornos.
"""

from __future__ import annotations

import json

import joblib

from src.config import (
    FEATURE_SPECS,
    METADATA_PATH,
    MODEL_PATH,
    RETENTION_CAPACITY,
)
from src.data.load_data import build_input_frame
from src.models.explain import local_contributions, probability
from src.models.recommend import build_recommendation, risk_tier


def validate_values(values: dict) -> list[str]:
    """Valida tipos, opciones y rangos antes de llamar al modelo."""
    errors: list[str] = []
    for spec in FEATURE_SPECS:
        key = spec["key"]
        if key not in values or values[key] is None or values[key] == "":
            errors.append(f"Falta el campo «{spec['label']}».")
            continue
        if spec["type"] == "number":
            try:
                number = float(values[key])
            except (TypeError, ValueError):
                errors.append(f"«{spec['label']}» debe ser numérico.")
                continue
            if not (spec["min"] <= number <= spec["max"]):
                errors.append(
                    f"«{spec['label']}» debe estar entre {spec['min']} y {spec['max']}."
                )
        elif str(values[key]) not in spec["options"]:
            errors.append(f"«{spec['label']}» tiene un valor no permitido: {values[key]}.")
    return errors


def validate_consistency(values: dict) -> list[str]:
    """Avisos de coherencia (no bloquean la predicción)."""
    warnings: list[str] = []
    tenure = float(values.get("tenure", 0))
    monthly = float(values.get("MonthlyCharges", 0))
    total = float(values.get("TotalCharges", 0))
    if tenure >= 1 and total < monthly:
        warnings.append(
            "El cargo acumulado es menor que un solo mes de facturación; "
            "revisa los datos del cliente."
        )
    if tenure == 0 and total > 0:
        warnings.append(
            "Un cliente con antigüedad 0 normalmente tiene cargo acumulado 0."
        )
    if values.get("InternetService") == "No" and values.get("TechSupport") not in {
        None, "No", "No internet service"
    }:
        warnings.append("Un cliente sin internet no debería tener soporte técnico contratado.")
    if values.get("PhoneService") == "No" and values.get("MultipleLines") == "Yes":
        warnings.append("Un cliente sin servicio telefónico no puede tener líneas múltiples.")
    return warnings


class ChurnPredictor:
    """Carga el artefacto entrenado y produce predicción + recomendación."""

    def __init__(self, model_path=MODEL_PATH, metadata_path=METADATA_PATH):
        self.model = joblib.load(model_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.thresholds = self.metadata["thresholds"]
        self.baselines = self.metadata["baselines"]

    def fitted_pipeline(self):
        """Devuelve el pipeline ya ajustado (dentro del calibrador si aplica)."""
        model = self.model
        calibrated = getattr(model, "calibrated_classifiers_", None)
        if calibrated:
            inner = calibrated[0]
            return getattr(inner, "estimator", getattr(inner, "base_estimator", model))
        return model

    def predict(self, values: dict) -> dict:
        errors = validate_values(values)
        if errors:
            raise ValueError("; ".join(errors))

        row = build_input_frame(values)
        probability_value = probability(self.model, row)
        tier = risk_tier(
            probability_value,
            self.thresholds["operating"],
            self.thresholds["high"],
        )
        drivers = local_contributions(self.model, row, self.baselines)
        recommendation = build_recommendation(
            probability_value,
            tier,
            values,
            drivers,
            self.thresholds,
            RETENTION_CAPACITY,
        )

        return {
            "probability": probability_value,
            "percent": round(probability_value * 100, 2),
            "prediction": int(probability_value >= self.thresholds["operating"]),
            "tier": tier,
            "tier_label": recommendation["tier_label"],
            "drivers": drivers,
            "recommendation": recommendation,
            "thresholds": self.thresholds,
            "warnings": validate_consistency(values),
        }
