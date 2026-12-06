"""Genera las figuras de evaluación y del análisis exploratorio.

Uso:
    python -m src.models.evaluate

Las figuras se construyen a partir de los artefactos reales de entrenamiento
(``metrics.json``, ``model_metadata.json`` y las predicciones sobre prueba).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import train_test_split  # noqa: E402

from src.config import (  # noqa: E402
    FIGURES_DIR,
    METADATA_PATH,
    METRICS_PATH,
    RANDOM_STATE,
    TARGET,
    TEST_SCORED_PATH,
    TEST_SIZE,
)
from src.data.load_data import clean_data, load_raw  # noqa: E402

PRIMARY = "#0f766e"
ACCENT = "#f59e0b"
DARK = "#1e293b"
MUTED = "#94a3b8"
RED = "#dc2626"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#e2e8f0",
        "axes.labelcolor": DARK,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.family": "DejaVu Sans",
        "grid.color": "#eef2f7",
        "savefig.facecolor": "white",
    }
)


def _save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_confusion(metrics: dict) -> None:
    c = metrics["test"]["confusion"]
    matrix = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(matrix, cmap="BuGn", aspect="auto")
    labels = [["Verdadero negativo", "Falso positivo"], ["Falso negativo", "Verdadero positivo"]]
    for i in range(2):
        for j in range(2):
            dark_cell = matrix[i, j] > matrix.max() / 2
            ax.text(
                j, i - 0.08, f"{matrix[i, j]:,}".replace(",", " "),
                ha="center", va="center", fontsize=18, fontweight="bold",
                color="white" if dark_cell else DARK,
            )
            ax.text(
                j, i + 0.22, labels[i][j], ha="center", va="center",
                fontsize=8.5, color="#e2e8f0" if dark_cell else "#64748b",
            )
    ax.set_xticks([0, 1], ["No abandona", "Abandona"])
    ax.set_yticks([0, 1], ["No abandona", "Abandona"])
    ax.set_xlabel("Predicción del modelo")
    ax.set_ylabel("Valor real")
    ax.set_title("Matriz de confusión · conjunto de prueba")
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, "matriz_confusion.png")


def plot_roc_pr(scored: pd.DataFrame, metrics: dict) -> None:
    y_true = scored["y_true"].to_numpy()
    proba = scored["y_proba"].to_numpy()

    fpr, tpr, _ = roc_curve(y_true, proba)
    precision, recall, _ = precision_recall_curve(y_true, proba)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    axes[0].plot(fpr, tpr, color=PRIMARY, lw=2.4)
    axes[0].plot([0, 1], [0, 1], "--", color=MUTED, lw=1)
    axes[0].fill_between(fpr, tpr, alpha=0.08, color=PRIMARY)
    axes[0].set_xlabel("Tasa de falsos positivos")
    axes[0].set_ylabel("Tasa de verdaderos positivos")
    axes[0].set_title(f"Curva ROC · AUC = {metrics['test']['roc_auc']:.3f}")
    axes[0].grid(True, lw=0.6)

    baseline = float(np.mean(y_true))
    axes[1].plot(recall, precision, color=ACCENT, lw=2.4)
    axes[1].axhline(baseline, ls="--", color=MUTED, lw=1)
    axes[1].fill_between(recall, precision, baseline, alpha=0.10, color=ACCENT)
    axes[1].set_xlabel("Recall (fugas detectadas)")
    axes[1].set_ylabel("Precisión")
    axes[1].set_title(f"Curva precisión-recall · AP = {metrics['test']['pr_auc']:.3f}")
    axes[1].grid(True, lw=0.6)
    axes[1].set_ylim(0, 1.02)
    _save(fig, "curvas_roc_pr.png")


def plot_distribution(scored: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    bins = np.linspace(0, 1, 31)
    ax.hist(scored.loc[scored.y_true == 0, "y_proba"], bins=bins, alpha=0.75,
            label="No abandonó", color=MUTED, edgecolor="white")
    ax.hist(scored.loc[scored.y_true == 1, "y_proba"], bins=bins, alpha=0.8,
            label="Abandonó", color=PRIMARY, edgecolor="white")
    ax.set_xlabel("Probabilidad estimada de abandono")
    ax.set_ylabel("Clientes")
    ax.set_title("Distribución de probabilidades por resultado real")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", lw=0.6)
    _save(fig, "distribucion_probabilidades.png")


def plot_calibration(scored: pd.DataFrame) -> None:
    fraction, mean_predicted = calibration_curve(
        scored["y_true"], scored["y_proba"], n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1, label="Calibración perfecta")
    ax.plot(mean_predicted, fraction, "o-", color=PRIMARY, lw=2, label="Modelo calibrado")
    ax.set_xlabel("Probabilidad media predicha")
    ax.set_ylabel("Frecuencia real de abandono")
    ax.set_title("Curva de calibración (isotónica)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, lw=0.6)
    _save(fig, "calibracion.png")


def plot_importance(metadata: dict) -> None:
    importance = metadata["importance"][:12][::-1]
    names = [row["label"] for row in importance]
    values = [row["importance"] for row in importance]
    errors = [row["std"] for row in importance]
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    ax.barh(names, values, xerr=errors, color=PRIMARY, alpha=0.85,
            error_kw={"ecolor": MUTED, "lw": 1})
    ax.set_xlabel("Caída media del AUC al permutar la variable")
    ax.set_title("Importancia de variables (permutación sobre prueba)")
    ax.grid(True, axis="x", lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _save(fig, "importancia_variables.png")


def plot_eda(raw: pd.DataFrame) -> None:
    data = clean_data(raw)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    shares = data["Contract"].value_counts(normalize=True)
    churn_by_contract = data.groupby("Contract")[TARGET].mean().reindex(shares.index)
    order = ["Month-to-month", "One year", "Two year"]
    bars = ax.bar(order, [churn_by_contract[c] * 100 for c in order],
                  color=[RED, ACCENT, PRIMARY], width=0.55)
    for bar, value in zip(bars, [churn_by_contract[c] * 100 for c in order]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f} %",
                ha="center", fontsize=10, color=DARK, fontweight="bold")
    ax.set_ylabel("Tasa de abandono (%)")
    ax.set_title("Abandono según tipo de contrato")
    ax.set_ylim(0, 50)
    ax.set_xticks(range(3), ["Mensual", "Anual", "Bienal"])
    ax.grid(True, axis="y", lw=0.6)
    _save(fig, "abandono_por_contrato.png")

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bins = np.arange(0, 75, 3)
    ax.hist(data.loc[data[TARGET] == 0, "tenure"], bins=bins, alpha=0.75,
            color=MUTED, label="No abandonó", edgecolor="white")
    ax.hist(data.loc[data[TARGET] == 1, "tenure"], bins=bins, alpha=0.85,
            color=PRIMARY, label="Abandonó", edgecolor="white")
    ax.set_xlabel("Antigüedad del cliente (meses)")
    ax.set_ylabel("Clientes")
    ax.set_title("Antigüedad y abandono")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", lw=0.6)
    _save(fig, "antiguedad_abandono.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.boxplot(
        [data.loc[data[TARGET] == 0, "MonthlyCharges"], data.loc[data[TARGET] == 1, "MonthlyCharges"]],
        tick_labels=["No abandonó", "Abandonó"],
        patch_artist=True,
        boxprops={"facecolor": "#ccfbf1", "edgecolor": PRIMARY},
        medianprops={"color": ACCENT, "lw": 2},
        whiskerprops={"color": MUTED},
        capprops={"color": MUTED},
        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": MUTED, "markeredgecolor": "none"},
    )
    ax.set_ylabel("Cargo mensual (USD)")
    ax.set_title("Cargo mensual según resultado")
    ax.grid(True, axis="y", lw=0.6)
    _save(fig, "cargo_mensual_abandono.png")

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    counts = data[TARGET].value_counts().sort_index()
    ax.pie(
        counts.values,
        labels=["Se queda", "Abandona"],
        colors=["#ccfbf1", PRIMARY],
        autopct=lambda pct: f"{pct:.1f} %",
        startangle=90,
        wedgeprops={"width": 0.42, "edgecolor": "white"},
        textprops={"color": DARK, "fontsize": 10},
    )
    ax.set_title("Balance de clases (7 043 clientes)")
    _save(fig, "balance_clases.png")


def plot_split(raw: pd.DataFrame) -> None:
    """Muestra que la partición conserva la proporción de la clase objetivo."""
    data = clean_data(raw)
    _, test = train_test_split(
        data, test_size=TEST_SIZE, stratify=data[TARGET], random_state=RANDOM_STATE
    )
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    rates = [data[TARGET].mean() * 100, (1 - test[TARGET].mean()) * 100, test[TARGET].mean() * 100]
    labels = ["Dataset completo", "Entrenamiento", "Prueba"]
    bars = ax.bar(labels, rates, color=[PRIMARY, "#14b8a6", ACCENT], width=0.55)
    for bar, value in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.6, f"{value:.2f} %",
                ha="center", fontsize=10, fontweight="bold", color=DARK)
    ax.set_ylim(0, 35)
    ax.set_ylabel("Clientes que abandonan (%)")
    ax.set_title("Estratificación de la partición 80/20")
    ax.grid(True, axis="y", lw=0.6)
    _save(fig, "particion_estratificada.png")


def main() -> None:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    scored = pd.read_csv(TEST_SCORED_PATH)
    raw = load_raw()

    plot_confusion(metrics)
    plot_roc_pr(scored, metrics)
    plot_distribution(scored)
    plot_calibration(scored)
    plot_importance(metadata)
    plot_eda(raw)
    plot_split(raw)

    print(f"Figuras generadas en {FIGURES_DIR}")
    for path in sorted(FIGURES_DIR.glob("*.png")):
        print(f"  - {path.name}")


if __name__ == "__main__":
    main()
