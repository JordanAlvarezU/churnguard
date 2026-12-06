"""Carga, verificación y limpieza del conjunto de datos Telco Customer Churn."""

from __future__ import annotations

import hashlib
import urllib.request

import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    DATASET_SHA256,
    DATASET_URL,
    FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    RAW_PATH,
    TARGET,
    TARGET_MAP,
)


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dataset(force: bool = False) -> str:
    """Descarga el CSV si no existe y comprueba su integridad con SHA-256.

    Devuelve el hash verificado. Si el archivo local no coincide con el hash
    esperado se vuelve a descargar, evitando entrenar con datos corruptos.
    """
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists() and not force:
        if _sha256(RAW_PATH) == DATASET_SHA256:
            return DATASET_SHA256
    urllib.request.urlretrieve(DATASET_URL, RAW_PATH)
    actual = _sha256(RAW_PATH)
    if actual != DATASET_SHA256:
        raise RuntimeError(
            f"El archivo descargado no coincide con el hash esperado.\n"
            f"esperado={DATASET_SHA256}\nobtenido={actual}"
        )
    return actual


def load_raw() -> pd.DataFrame:
    """Lee el CSV original sin transformarlo."""
    ensure_dataset()
    return pd.read_csv(RAW_PATH)


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza determinista de las variables de entrada.

    Se aplica igual en entrenamiento y en la app para evitar divergencias:
    - ``TotalCharges`` llega como texto con 11 celdas vacías; todas ellas
      corresponden a clientes con ``tenure = 0`` (recién ingresados), por lo
      que su cargo acumulado real es 0.
    - ``SeniorCitizen`` se normaliza de 0/1 a No/Yes para tratarla como el
      resto de variables categóricas.
    """
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]

    out["TotalCharges"] = pd.to_numeric(
        out["TotalCharges"].astype("string").str.strip(), errors="coerce"
    )
    out.loc[out["TotalCharges"].isna() & (out["tenure"] == 0), "TotalCharges"] = 0.0
    if out["TotalCharges"].isna().any():
        raise ValueError("TotalCharges contiene nulos que no corresponden a tenure = 0")

    out["SeniorCitizen"] = (
        out["SeniorCitizen"].astype(str).str.strip().replace({"0": "No", "1": "Yes"})
    )
    if not out["SeniorCitizen"].isin(["No", "Yes"]).all():
        raise ValueError("SeniorCitizen contiene valores fuera de {0, 1, No, Yes}")

    for column in CATEGORICAL_FEATURES:
        out[column] = out[column].astype(str).str.strip()

    for column in NUMERIC_FEATURES:
        out[column] = pd.to_numeric(out[column], errors="raise")

    return out


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza completa: features + variable objetivo, sin el identificador."""
    out = clean_features(df)
    if TARGET in out.columns:
        out[TARGET] = out[TARGET].map(TARGET_MAP).astype("int8")
        if out[TARGET].isna().any():
            raise ValueError("La variable objetivo contiene etiquetas no reconocidas")
    return out.drop(columns=[ID_COLUMN], errors="ignore")


def build_input_frame(values: dict) -> pd.DataFrame:
    """Construye una fila de entrada a partir de un diccionario de la app."""
    missing = [column for column in FEATURES if column not in values]
    if missing:
        raise ValueError(f"Faltan variables de entrada: {missing}")
    row = {column: values[column] for column in FEATURES}
    return clean_features(pd.DataFrame([row]))
