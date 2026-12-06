"""Coherencia de las recomendaciones y validación de formularios."""

import pytest

from src.app.presets import PRESETS
from src.models.predictor import ChurnPredictor, validate_consistency, validate_values


@pytest.fixture(scope="module")
def predictor():
    return ChurnPredictor()


def _actions_text(result) -> str:
    return " ".join(result["recommendation"]["actions"]).lower()


def test_high_risk_gets_priority_and_incentive(predictor):
    result = predictor.predict(PRESETS[0]["values"])
    assert result["tier"] == "alto"
    text = _actions_text(result)
    assert "48 horas" in text
    assert "descuento" in text
    assert result["recommendation"]["title"] == "Protocolo de retención prioritario"


def test_medium_risk_gets_proactive_contact(predictor):
    result = predictor.predict(PRESETS[1]["values"])
    assert result["tier"] == "medio"
    text = _actions_text(result)
    assert "7 días" in text
    assert "contacto" in result["recommendation"]["title"].lower()


def test_low_risk_gets_no_incentive(predictor):
    result = predictor.predict(PRESETS[2]["values"])
    assert result["tier"] == "bajo"
    assert "descuento" not in _actions_text(result)
    assert "no consumir presupuesto" in _actions_text(result)


def test_recommendation_mentions_real_probability(predictor):
    result = predictor.predict(PRESETS[0]["values"])
    rationale = result["recommendation"]["rationale"]
    assert f"{result['percent']:.1f} %" in rationale
    assert len(result["recommendation"]["actions"]) >= 3


def test_drivers_are_derived_from_the_model(predictor):
    result = predictor.predict(PRESETS[0]["values"])
    assert 1 <= len(result["drivers"]) <= 4
    for driver in result["drivers"]:
        assert driver["feature"]
        assert isinstance(driver["delta"], float)
        assert abs(driver["delta"]) > 0


def test_validation_rejects_out_of_range(predictor):
    values = dict(PRESETS[0]["values"])
    values["tenure"] = 999
    errors = validate_values(values)
    assert any("Antigüedad" in error for error in errors)
    with pytest.raises(ValueError):
        predictor.predict(values)


def test_validation_rejects_unknown_category():
    values = dict(PRESETS[0]["values"])
    values["Contract"] = "Lifetime"
    errors = validate_values(values)
    assert any("contrato" in error.lower() for error in errors)


def test_validation_detects_missing_field():
    values = dict(PRESETS[0]["values"])
    values.pop("MonthlyCharges")
    errors = validate_values(values)
    assert any("Cargo mensual" in error for error in errors)


def test_consistency_warnings():
    values = dict(PRESETS[0]["values"])
    values["TotalCharges"] = 10.0
    warnings = validate_consistency(values)
    assert warnings, "Debe avisar de un cargo acumulado incoherente"
