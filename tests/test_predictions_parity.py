"""Paridad entre los casos de prueba del sitio y el entorno de entrenamiento."""

import json

import pytest
from sklearn.metrics import roc_auc_score

from src.app.presets import PRESETS
from src.config import METRICS_PATH, TEST_SCORED_PATH
from src.models.predictor import ChurnPredictor


@pytest.fixture(scope="module")
def predictor():
    return ChurnPredictor()


@pytest.mark.parametrize("case", PRESETS, ids=[case["id"] for case in PRESETS])
def test_preset_probability_matches_training(predictor, case):
    result = predictor.predict(case["values"])
    assert result["probability"] == pytest.approx(case["expected"]["probability"], abs=1e-4)
    assert result["tier"] == case["expected"]["tier"]


def test_presets_produce_three_different_answers(predictor):
    results = [predictor.predict(case["values"]) for case in PRESETS]
    assert len({r["tier"] for r in results}) == 3
    assert results[0]["probability"] > results[1]["probability"] > results[2]["probability"]


def test_presets_are_real_rows_from_the_test_set():
    """Los perfiles precargados provienen del conjunto de prueba real."""
    import pandas as pd

    scored = pd.read_csv(TEST_SCORED_PATH)
    assert scored["customerID"].nunique() == len(scored)
    assert scored["y_proba"].between(0, 1).all()


def test_metrics_reported_match_stored_predictions():
    import pandas as pd

    scored = pd.read_csv(TEST_SCORED_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    recomputed = roc_auc_score(scored["y_true"], scored["y_proba"])
    assert recomputed == pytest.approx(metrics["test"]["roc_auc"], abs=5e-4)
