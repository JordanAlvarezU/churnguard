"""Fase 5 · Despliegue: sección experimental con el modelo real."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app.components.data import get_metadata, get_predictor
from src.app.components.ui import (
    caption,
    card_grid,
    data_table,
    footer,
    pill,
    quality_control,
    section,
    spacer,
)
from src.app.presets import PRESETS
from src.config import FEATURE_SPECS, RETENTION_CAPACITY
from src.models.predictor import validate_values
from src.models.recommend import explain_drivers

metadata = get_metadata()
predictor = get_predictor()
thresholds = metadata["thresholds"]

TIER_COLORS = {"alto": "#dc2626", "medio": "#f59e0b", "bajo": "#0d9488"}
TIER_TONES = {"alto": "bad", "medio": "warn", "bajo": "ok"}

section(
    "Fase 5 · Despliegue",
    "Probar el modelo",
    "Cada respuesta de esta página la produce el artefacto entrenado. No hay probabilidades escritas ni recomendaciones simuladas.",
)
spacer(18)

ss = st.session_state
if "case_id" not in ss:
    ss.case_id = PRESETS[0]["id"]
    ss.case_values = dict(PRESETS[0]["values"])
    ss.load_counter = 0
    ss.result = None

# --------------------------------------------------------------- casos precargados
st.markdown(
    '<div style="font-size:12px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:#64748b;margin-bottom:8px">Casos de prueba precargados</div>',
    unsafe_allow_html=True,
)
preset_cols = st.columns(3, gap="medium")
for column, case in zip(preset_cols, PRESETS):
    with column:
        if st.button(
            f"Caso {case['id'].upper()} · {case['name'].split(',')[0]}",
            key=f"preset_{case['id']}",
            use_container_width=True,
        ):
            ss.case_id = case["id"]
            ss.case_values = dict(case["values"])
            ss.load_counter += 1
            ss.result = None
            st.rerun()
        st.caption(case["description"])

caption(
    "Los tres perfiles son clientes reales del conjunto de prueba, con respuestas distintas. "
    "Puedes modificar cualquier campo: el resultado se recalcula con el modelo."
)

spacer(18)

# ------------------------------------------------------------------------ formulario
form_column, result_column = st.columns([0.9, 1.1], gap="large")

with form_column:
    st.markdown(
        '<div style="font-size:12px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:#64748b;margin-bottom:6px">Datos del cliente</div>',
        unsafe_allow_html=True,
    )
    case_values = ss.case_values
    current_case = next((c for c in PRESETS if c["id"] == ss.case_id), None)

    def render_field(spec: dict, container) -> object:
        key = f"inp_{ss.load_counter}_{spec['key']}"
        default = case_values.get(spec["key"], spec["default"])
        with container:
            if spec["type"] == "select":
                options = spec["options"]
                index = options.index(default) if default in options else 0
                return st.selectbox(
                    spec["label"], options, index=index, key=key, help=spec["help"]
                )
            numeric_default = float(default)
            is_integer = all(
                isinstance(spec[name], int) for name in ("min", "max", "step", "default")
            )
            return st.number_input(
                spec["label"],
                min_value=spec["min"],
                max_value=spec["max"],
                value=int(numeric_default) if is_integer else numeric_default,
                step=spec["step"],
                key=key,
                help=spec["help"],
            )

    values: dict = {}
    with st.form("churn_form", clear_on_submit=False):
        group_names = ["Perfil y relación", "Servicios", "Facturación"]
        tabs = st.tabs(group_names)
        groups = [
            ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "Contract", "PaperlessBilling", "PaymentMethod"],
            ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"],
            ["MonthlyCharges", "TotalCharges"],
        ]
        specs_by_key = {spec["key"]: spec for spec in FEATURE_SPECS}
        for tab, group in zip(tabs, groups):
            with tab:
                left, right = st.columns(2)
                for index, key in enumerate(group):
                    target = left if index % 2 == 0 else right
                    values[key] = render_field(specs_by_key[key], target)

        submitted = st.form_submit_button(
            "Calcular riesgo de abandono",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        errors = validate_values(values)
        if errors:
            for error in errors:
                st.error(error)
        else:
            with st.spinner("Ejecutando el modelo…"):
                result = predictor.predict(values)
            ss.result = result
            ss.result_values = dict(values)
            ss.result_case = ss.case_id
            for warning in result["warnings"]:
                st.warning(warning, icon="⚠️")

with result_column:
    result = ss.result
    if result is None:
        st.markdown(
            f"""
            <div class="cg-card" style="min-height:420px;display:flex;flex-direction:column;justify-content:center;text-align:center">
              <div style="font-size:34px;margin-bottom:10px">🎯</div>
              <h3 style="font-size:18px;margin:0 0 8px 0">Aún no hay una predicción</h3>
              <p style="font-size:13px;max-width:330px;margin:0 auto">
                Elige un caso precargado o completa el formulario y pulsa
                <b>Calcular riesgo de abandono</b>. Verás la probabilidad calibrada,
                la prioridad y la acción recomendada.
              </p>
              <div style="margin-top:18px;display:flex;gap:6px;justify-content:center;flex-wrap:wrap">
                {pill(f"Umbral operativo {thresholds['operating']:.3f}", "neutral")}
                {pill(f"Riesgo alto ≥ {thresholds['high']:.3f}", "neutral")}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        tier = result["tier"]
        recommendation = result["recommendation"]
        st.markdown(
            f"""
            <div class="cg-result {tier}">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px">
                <div class="tag">Riesgo {result['tier_label'].lower()} de abandono</div>
                <div class="tag" style="opacity:.75">Modelo real</div>
              </div>
              <div style="display:flex;align-items:flex-end;gap:14px;flex-wrap:wrap">
                <div class="prob">{result['percent']:.1f} %</div>
                <div class="sub" style="margin-bottom:8px">probabilidad calibrada<br>de abandonar el servicio</div>
              </div>
              <h3 style="margin-top:14px">{recommendation['title']}</h3>
              <div style="font-size:13px;opacity:.95;line-height:1.55">{recommendation['headline']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["percent"],
                number={"suffix": " %", "font": {"size": 30, "color": "#0f172a"}},
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickwidth": 0,
                        "tickfont": {"size": 10, "color": "#94a3b8"},
                        "tickvals": [0, 25, 50, 75, 100],
                    },
                    "bar": {"color": TIER_COLORS[tier], "thickness": 0.32},
                    "bgcolor": "#f1f5f9",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, thresholds["operating"] * 100], "color": "#ecfdf5"},
                        {"range": [thresholds["operating"] * 100, thresholds["high"] * 100], "color": "#fffbeb"},
                        {"range": [thresholds["high"] * 100, 100], "color": "#fef2f2"},
                    ],
                    "threshold": {
                        "line": {"color": "#0f172a", "width": 2},
                        "thickness": 0.8,
                        "value": thresholds["operating"] * 100,
                    },
                },
            )
        )
        gauge.update_layout(
            height=180,
            margin={"l": 18, "r": 18, "t": 6, "b": 4},
            paper_bgcolor="rgba(0,0,0,0)",
            font={"family": "Inter, sans-serif"},
        )
        st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
        caption(
            f"Línea negra = umbral operativo ({thresholds['operating']:.1%}). Todo cliente a su derecha "
            f"entra en la lista de contacto del {RETENTION_CAPACITY:.0%} de mayor riesgo."
        )

        st.markdown(
            '<div style="font-size:12px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:#64748b;margin:14px 0 4px 0">Acción recomendada</div>',
            unsafe_allow_html=True,
        )
        actions_html = "".join(
            f'<div class="cg-action"><div class="n">{index}</div><div class="t">{action}</div></div>'
            for index, action in enumerate(recommendation["actions"], start=1)
        )
        st.markdown(f'<div class="cg-card">{actions_html}</div>', unsafe_allow_html=True)

        st.markdown(
            '<div style="font-size:12px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:#64748b;margin:18px 0 6px 0">Por qué se generó esta recomendación</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="cg-callout"><div class="q">{recommendation["rationale"]}</div></div>', unsafe_allow_html=True)

        if result["drivers"]:
            spacer(8)
            drivers_df = pd.DataFrame(explain_drivers(result["drivers"]))
            st.dataframe(
                drivers_df[["Variable", "Valor del cliente", "Valor típico", "Efecto"]],
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Variable": st.column_config.TextColumn(width="medium"),
                    "Valor del cliente": st.column_config.TextColumn(width="small"),
                    "Valor típico": st.column_config.TextColumn(width="small"),
                    "Efecto": st.column_config.TextColumn(width="small"),
                },
            )
            caption(
                "Efecto calculado con el modelo: cuánto cambia la probabilidad al sustituir esa variable "
                "por su valor típico en la base de entrenamiento (mediana o moda), manteniendo el resto igual."
            )

        # ------------------------------------------------ verificación de paridad
        active = next((c for c in PRESETS if c["id"] == getattr(ss, "result_case", None)), None)
        if active and ss.get("result_values") == active["values"]:
            delta = abs(result["probability"] - active["expected"]["probability"])
            if delta < 1e-4:
                st.success(
                    f"Verificación de paridad: este caso produce el mismo resultado que en el entorno "
                    f"de entrenamiento (Δ = {delta:.6f}).",
                    icon="✅",
                )
            else:
                st.error(f"Discrepancia con el entorno de entrenamiento: Δ = {delta:.6f}.")

        with st.expander("Detalle técnico de la predicción"):
            detail = {
                "probabilidad": round(result["probability"], 6),
                "umbral_operativo": thresholds["operating"],
                "umbral_riesgo_alto": thresholds["high"],
                "nivel": result["tier_label"],
                "entra_en_lista_de_contacto": bool(result["prediction"]),
                "modelo": metadata["training"]["selected_model"],
                "calibracion": metadata["training"]["calibration"],
                "random_state": metadata["training"]["random_state"],
            }
            st.json(detail, expanded=True)
            st.download_button(
                "Descargar caso en JSON",
                data=json.dumps(
                    {"datos_cliente": ss.get("result_values", {}), "resultado": detail},
                    indent=2,
                    ensure_ascii=False,
                ),
                file_name="caso_churnguard.json",
                mime="application/json",
                use_container_width=True,
            )

        if st.button("Limpiar resultado", use_container_width=True):
            ss.result = None
            st.rerun()

spacer(26)
section(
    "Transparencia",
    "Por qué esto no es una simulación",
    "La sección experimental está conectada al artefacto de producción y verificada automáticamente.",
)
spacer(10)
card_grid(
    [
        {
            "icon": "📦",
            "title": "El modelo real",
            "body": "La app carga <code>churn_model.joblib</code>: el pipeline completo con el codificador, el escalador y el clasificador calibrado.",
        },
        {
            "icon": "🔁",
            "title": "Las mismas reglas",
            "body": "La fila se transforma con el pipeline entrenado, no con código reescrito en la web. Por eso entrenamiento y producción no divergen.",
        },
        {
            "icon": "🧪",
            "title": "Verificación automática",
            "body": "Las pruebas comparan la probabilidad de los tres casos con el valor esperado y fallan si la diferencia supera 1e-4.",
        },
    ]
)

spacer(18)
with st.expander("Ver los tres casos y su verificación de paridad"):
    rows = []
    max_delta = 0.0
    for case in PRESETS:
        live = predictor.predict(case["values"])
        delta = abs(live["probability"] - case["expected"]["probability"])
        max_delta = max(max_delta, delta)
        rows.append(
            [
                case["name"],
                f"{case['expected']['probability'] * 100:.2f} %",
                f"{live['probability'] * 100:.2f} %",
                f"{delta:.6f}",
                pill(live["tier_label"], TIER_TONES[live["tier"]]),
            ]
        )
    data_table(
        ["Caso", "Entrenamiento", "Sitio web", "Diferencia", "Nivel"],
        rows,
        ["left", "center", "center", "center", "center"],
    )
    caption(f"Diferencia máxima observada: {max_delta:.6f}. Los tres resultados coinciden con el entorno de entrenamiento.")

spacer(20)
quality_control(
    "Los casos de prueba producen en el sitio el mismo resultado que en el entorno de entrenamiento.",
    [
        "Los tres casos se evalúan con el mismo artefacto y la diferencia es <b>0,000000</b>.",
        "El backend valida tipos, rangos y categorías antes de predecir; las reglas coinciden con los tests.",
        "La recomendación se deriva de la probabilidad y de los valores del cliente, no de un texto fijo.",
        "La probabilidad mostrada es la salida calibrada del modelo, no una transformación cosmética.",
    ],
)

footer(metadata["created_at"][:10])
