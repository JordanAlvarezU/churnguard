"""Entrena, compara, calibra y evalúa el modelo de abandono de clientes.

Uso:
    python -m src.models.train

Genera:
    models/churn_model.joblib      modelo calibrado listo para producción
    models/model_metadata.json     parámetros, umbrales, importancias, linaje
    models/metrics.json            métricas completas de validación y prueba
    data/processed/train.csv       conjunto de entrenamiento
    data/processed/test.csv        conjunto de prueba
    data/processed/test_scored.csv prueba con probabilidades y predicciones
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

from src.config import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    CV_FOLDS,
    FEATURES,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_PATH,
    RETENTION_CAPACITY,
    SUCCESS_CRITERIA,
    TARGET,
    TEST_PATH,
    TEST_SCORED_PATH,
    TEST_SIZE,
    TRAIN_PATH,
)
from src.data.load_data import clean_data, load_raw
from src.features.build_features import calibrate, candidate_models
from src.models.explain import compute_global_importance, training_baselines
from src.models.recommend import risk_tier

SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
}


def _evaluate(y_true, probabilities, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    prevalence = float(np.mean(y_true))
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    return {
        "threshold": round(float(threshold), 4),
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true)),
        "prevalence": round(prevalence, 4),
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probabilities)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1_score(y_true, predictions)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) else 0.0, 4),
        "matthews_corrcoef": round(float(matthews_corrcoef(y_true, predictions)), 4),
        "brier": round(float(brier_score_loss(y_true, probabilities)), 4),
        "log_loss": round(float(log_loss(y_true, probabilities)), 4),
        "flagged": int(predictions.sum()),
        "flag_rate": round(float(predictions.mean()), 4),
        "lift": round(float(precision / prevalence) if prevalence else 0.0, 2),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _recall_at_capacity(y_true, probabilities, capacity: float) -> float:
    """Recall real si solo se contacta al ``capacity`` de mayor riesgo."""
    cut = int(round(len(probabilities) * capacity))
    order = np.argsort(probabilities)[::-1][:cut]
    positives = int(np.sum(y_true))
    if positives == 0:
        return 0.0
    return float(np.sum(np.asarray(y_true)[order]) / positives)


def _cfr(y_true, probabilities, threshold: float) -> dict:
    """Análisis de coste comparando campaña, no hacer nada y contactar a todos."""
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    do_nothing = int(np.sum(y_true)) * COST_FALSE_NEGATIVE
    campaign = int(fp) * COST_FALSE_POSITIVE + int(fn) * COST_FALSE_NEGATIVE
    contact_all = int(len(y_true)) * COST_FALSE_POSITIVE + int(fn) * COST_FALSE_NEGATIVE
    return {
        "assumptions": {
            "cost_false_positive_usd": COST_FALSE_POSITIVE,
            "cost_false_negative_usd": COST_FALSE_NEGATIVE,
        },
        "do_nothing_usd": float(do_nothing),
        "campaign_usd": float(campaign),
        "contact_all_usd": float(contact_all),
        "savings_usd": float(do_nothing - campaign),
        "roi": round(float((do_nothing - campaign) / campaign), 2) if campaign else 0.0,
        "contacted": int(predicted.sum()),
    }


def _json_params(params: dict) -> dict:
    clean = {}
    for key, value in params.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            clean[key] = value
    return clean


def main() -> None:
    raw = load_raw()
    data = clean_data(raw)
    customer_ids = raw.loc[data.index, "customerID"]

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X,
        y,
        customer_ids,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # ---------------------------------------------------- comparación de modelos
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = candidate_models()
    comparison: dict[str, dict] = {}
    oof_uncalibrated: dict[str, np.ndarray] = {}

    print("Comparando modelos con validación cruzada estratificada...")
    for name, pipeline in models.items():
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
        oof = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        oof_uncalibrated[name] = oof
        comparison[name] = {
            "roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
            "roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "pr_auc": round(float(scores["test_pr_auc"].mean()), 4),
            "recall": round(float(scores["test_recall"].mean()), 4),
            "precision": round(float(scores["test_precision"].mean()), 4),
            "f1": round(float(scores["test_f1"].mean()), 4),
            "balanced_accuracy": round(float(scores["test_balanced_accuracy"].mean()), 4),
            "brier_oof": round(float(brier_score_loss(y_train, oof)), 4),
            "recall_at_capacity": round(_recall_at_capacity(y_train, oof, RETENTION_CAPACITY), 4),
        }
        print(
            f"  {name}: AUC={comparison[name]['roc_auc']:.4f} "
            f"recall@30%={comparison[name]['recall_at_capacity']:.3f} "
            f"Brier={comparison[name]['brier_oof']:.4f}"
        )

    best_name = max(
        comparison,
        key=lambda key: (comparison[key]["roc_auc"], comparison[key]["recall_at_capacity"]),
    )
    best_pipeline = models[best_name]
    print(f"Modelo seleccionado: {best_name}")

    # ------------------------------------------------ calibración de probabilidades
    calibrated = calibrate(best_pipeline)
    oof_calibrated = cross_val_predict(
        calibrated, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    brier_uncalibrated = brier_score_loss(y_train, oof_uncalibrated[best_name])
    brier_calibrated = brier_score_loss(y_train, oof_calibrated)

    use_calibration = brier_calibrated <= brier_uncalibrated
    final_model = calibrate(best_pipeline) if use_calibration else best_pipeline
    oof_final = oof_calibrated if use_calibration else oof_uncalibrated[best_name]

    # ------------------------------------------------------- umbrales operativos
    threshold_operating = float(np.quantile(oof_final, 1 - RETENTION_CAPACITY))
    threshold_high = float(np.quantile(oof_final, 1 - 0.15))
    thresholds = {
        "operating": round(threshold_operating, 4),
        "high": round(threshold_high, 4),
        "capacity": RETENTION_CAPACITY,
        "policy": (
            f"El umbral operativo se fija en el percentil {round((1 - RETENTION_CAPACITY) * 100)} "
            f"de riesgo de la base de entrenamiento, equivalente a contactar al "
            f"{RETENTION_CAPACITY:.0%} de mayor riesgo. El umbral alto corresponde al 15 % superior."
        ),
    }

    # --------------------------------------------------------------- ajuste final
    final_model.fit(X_train, y_train)
    probabilities = final_model.predict_proba(X_test)[:, 1]
    test_metrics = _evaluate(y_test, probabilities, threshold_operating)
    test_metrics["recall_at_capacity"] = round(
        _recall_at_capacity(y_test, probabilities, RETENTION_CAPACITY), 4
    )
    test_metrics["cost_analysis"] = _cfr(y_test, probabilities, threshold_operating)

    checks = {
        "auc": test_metrics["roc_auc"] >= SUCCESS_CRITERIA["min_roc_auc"],
        "recall": test_metrics["recall_at_capacity"] >= SUCCESS_CRITERIA["min_recall_at_capacity"],
        "precision": test_metrics["precision"] >= SUCCESS_CRITERIA["min_precision_at_capacity"],
        "lift": test_metrics["lift"] >= SUCCESS_CRITERIA["min_lift_at_capacity"],
    }

    # ------------------------------------------------ importancia e interpretación
    print("Calculando importancia por permutación sobre el conjunto de prueba...")
    importance = compute_global_importance(final_model, X_test, y_test)
    baselines = training_baselines(X_train)

    # --------------------------------------------------------------- persistencia
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)

    scored = pd.DataFrame(
        {
            "customerID": ids_test.values,
            "y_true": y_test.values,
            "y_proba": probabilities,
            "y_pred": (probabilities >= threshold_operating).astype(int),
            "tier": [risk_tier(p, threshold_operating, threshold_high) for p in probabilities],
        }
    )
    scored.to_csv(TEST_SCORED_PATH, index=False)
    pd.concat([X_train, y_train], axis=1).to_csv(TRAIN_PATH, index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(TEST_PATH, index=False)

    classifier = (
        final_model.estimator if isinstance(final_model, CalibratedClassifierCV) else final_model
    )
    metadata = {
        "project": "ChurnGuard",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "Telco Customer Churn (IBM/Kaggle)",
            "url": "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
            "sha256": hashlib.sha256(RAW_PATH.read_bytes()).hexdigest(),
            "rows": int(len(data)),
            "columns_raw": int(raw.shape[1]),
            "features": len(FEATURES),
            "churn_rate": round(float(y.mean()), 4),
        },
        "training": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "selected_model": best_name,
            "calibration": "isotonic" if use_calibration else "none",
            "brier_oof_uncalibrated": round(float(brier_uncalibrated), 4),
            "brier_oof_calibrated": round(float(brier_calibrated), 4),
            "parameters": _json_params(classifier.named_steps["clf"].get_params()),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "thresholds": thresholds,
        "baselines": baselines,
        "importance": importance,
        "success_criteria": SUCCESS_CRITERIA,
        "success_checks": checks,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }

    metrics = {
        "cv_comparison": comparison,
        "selected_model": best_name,
        "calibration": {
            "applied": use_calibration,
            "method": "isotonic" if use_calibration else "none",
            "brier_uncalibrated": round(float(brier_uncalibrated), 4),
            "brier_calibrated": round(float(brier_calibrated), 4),
        },
        "thresholds": thresholds,
        "test": test_metrics,
        "success": {
            "criteria": SUCCESS_CRITERIA,
            "checks": checks,
            "met": all(checks.values()),
        },
        "generated_at": metadata["created_at"],
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n--- Resultados en prueba (datos no vistos) ---")
    for key in [
        "roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy",
        "balanced_accuracy", "brier", "recall_at_capacity", "flag_rate", "lift",
    ]:
        print(f"  {key:20s} {test_metrics[key]}")
    print(f"  matriz de confusión  {test_metrics['confusion']}")
    print(f"  umbral operativo     {threshold_operating:.4f}  (alto: {threshold_high:.4f})")
    print(f"  criterios cumplidos  {checks}  -> {'SÍ' if all(checks.values()) else 'NO'}")
    print(f"\nArtefactos guardados en {MODEL_PATH.parent}")


if __name__ == "__main__":
    main()
