"""Carga de artefactos con caché para la aplicación."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import (
    FIGURES_DIR,
    METADATA_PATH,
    METRICS_PATH,
    TEST_SCORED_PATH,
)
from src.models.predictor import ChurnPredictor


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Cargando el modelo entrenado…")
def get_predictor() -> ChurnPredictor:
    return ChurnPredictor()


@st.cache_data(show_spinner=False)
def get_scored() -> pd.DataFrame:
    return pd.read_csv(TEST_SCORED_PATH)


def figure(name: str):
    """Ruta de una figura generada por el pipeline de evaluación."""
    return str(FIGURES_DIR / name)


def pct(value: float, decimals: int = 1) -> str:
    return f"{value * 100:.{decimals}f} %"


def num(value: float, decimals: int = 0) -> str:
    return f"{value:,.{decimals}f}".replace(",", " ")
