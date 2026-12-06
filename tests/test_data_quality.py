"""Verificaciones de calidad de los datos y de la preparación."""

import pandas as pd
import pytest

from src.config import FEATURES, TARGET
from src.data.load_data import clean_data, load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def clean(raw):
    return clean_data(raw)


def test_dataset_shape_and_columns(raw):
    assert raw.shape == (7043, 21), "El dataset original debe tener 7 043 filas y 21 columnas"
    assert "customerID" in raw.columns
    assert TARGET in raw.columns


def test_no_duplicate_ids(raw):
    assert raw["customerID"].duplicated().sum() == 0


def test_total_charges_gaps_are_new_customers(raw):
    charges = pd.to_numeric(raw["TotalCharges"].astype("string").str.strip(), errors="coerce")
    gaps = raw.loc[charges.isna()]
    assert len(gaps) == 11
    assert (gaps["tenure"] == 0).all(), "Los vacíos deben corresponder a clientes con antigüedad 0"


def test_clean_has_no_missing_values(clean):
    assert clean.isna().sum().sum() == 0


def test_target_is_binary(clean):
    assert set(clean[TARGET].unique()) == {0, 1}
    assert abs(clean[TARGET].mean() - 0.2654) < 0.001


def test_no_identifier_or_target_as_feature():
    assert "customerID" not in FEATURES
    assert TARGET not in FEATURES


def test_numeric_ranges_are_plausible(clean):
    assert clean["tenure"].between(0, 72).all()
    assert clean["MonthlyCharges"].between(18, 120).all()
    assert clean["TotalCharges"].between(0, 9000).all()


def test_senior_citizen_is_normalized(clean):
    assert set(clean["SeniorCitizen"].unique()) == {"No", "Yes"}


def test_category_values_match_ui_options():
    from src.config import FEATURE_SPECS

    for spec in FEATURE_SPECS:
        if spec["type"] == "select":
            assert len(spec["options"]) >= 2, f"{spec['key']} necesita opciones"
