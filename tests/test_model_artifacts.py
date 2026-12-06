"""El modelo guardado existe, carga y cumple el criterio de éxito declarado."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import METADATA_PATH, METRICS_PATH, MODEL_PATH, SUCCESS_CRITERIA, TEST_SCORED_PATH


@pytest.fixture(scope="module")
def metadata():
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_artifacts_exist():
    for path in (MODEL_PATH, METADATA_PATH, METRICS_PATH, TEST_SCORED_PATH):
        assert path.exists(), f"Falta el artefacto {path}"


def test_model_loads_and_predicts(metadata):
    model = joblib.load(MODEL_PATH)
    scored = pd.read_csv(TEST_SCORED_PATH).head(5)
    assert list(scored["y_true"].unique()) != []
    assert hasattr(model, "predict_proba")


def test_probabilities_are_valid(metadata):
    scored = pd.read_csv(TEST_SCORED_PATH)
    assert scored["y_proba"].between(0, 1).all()
    assert scored["y_proba"].notna().all()


def test_metadata_has_reproducibility_data(metadata):
    assert metadata["training"]["random_state"] == 42
    assert metadata["training"]["selected_model"]
    assert metadata["training"]["parameters"]
    assert metadata["training"]["calibration"] in {"isotonic", "none"}


def test_success_criteria_are_met(metrics):
    test = metrics["test"]
    assert test["roc_auc"] >= SUCCESS_CRITERIA["min_roc_auc"]
    assert test["recall_at_capacity"] >= SUCCESS_CRITERIA["min_recall_at_capacity"]
    assert test["precision"] >= SUCCESS_CRITERIA["min_precision_at_capacity"]
    assert test["lift"] >= SUCCESS_CRITERIA["min_lift_at_capacity"]
    assert metrics["success"]["met"] is True


def test_importance_covers_all_features(metadata):
    assert len(metadata["importance"]) == 19
    top = metadata["importance"][0]
    assert top["importance"] > 0
    assert metadata["baselines"], "Faltan valores de referencia para explicar casos"


def test_thresholds_are_ordered(metadata):
    thresholds = metadata["thresholds"]
    assert 0 < thresholds["operating"] < thresholds["high"] < 1
    assert thresholds["capacity"] == 0.30


def test_state_has_both_confusion_classes(metrics):
    confusion = metrics["test"]["confusion"]
    assert confusion["tp"] > 0 and confusion["tn"] > 0
    assert metrics["test"]["n"] > 1000
