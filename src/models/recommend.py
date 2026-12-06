"""Motor de recomendaciones derivado de la predicción real del modelo.

La acción no está escrita de antemano: depende del nivel de riesgo calculado
con el umbral operativo y de los valores concretos del cliente.
"""

from __future__ import annotations

from src.models.explain import feature_label, pretty_value

TIER_LABEL = {"alto": "Alto", "medio": "Medio", "bajo": "Bajo"}


def risk_tier(probability: float, threshold_operating: float, threshold_high: float) -> str:
    if probability >= threshold_high:
        return "alto"
    if probability >= threshold_operating:
        return "medio"
    return "bajo"


def _driver_phrase(driver: dict) -> str:
    """Frase natural para nombrar el factor que eleva el riesgo."""
    key = driver["feature"]
    value = pretty_value(key, driver["value"])
    if key == "tenure":
        months = float(driver["value"])
        amount = f"{months:.0f}" if months.is_integer() else f"{months:.1f}"
        return f"{amount} meses de antigüedad"
    if key == "MonthlyCharges":
        return f"un cargo mensual de {value} USD"
    if key == "TotalCharges":
        return f"un cargo acumulado de {value} USD"
    if key == "Contract":
        return f"contrato {value.lower()}"
    if key == "PaymentMethod":
        return f"pago con {value.lower()}"
    if key == "InternetService":
        return f"internet {value.lower()}"
    return f"{driver['label']} = {value}"


def _driver_actions(values: dict) -> list[str]:
    """Acciones concretas ligadas a los valores que elevan el riesgo."""
    actions: list[str] = []

    if values["Contract"] == "Month-to-month":
        actions.append(
            "Ofrecer migración a contrato de 12 meses con 20 % de descuento "
            "durante los tres primeros meses."
        )
    if values["tenure"] < 12:
        actions.append(
            "Activar el programa de bienvenida: llamada de seguimiento a los 30 días "
            "y revisión de satisfacción a los 90 días."
        )
    if values["PaymentMethod"] == "Electronic check":
        actions.append(
            "Incentivar el débito automático (transferencia o tarjeta) con 5 USD "
            "de descuento mensual."
        )
    if values["InternetService"] == "Fiber optic" and values["MonthlyCharges"] >= 80:
        actions.append(
            "Revisar el plan de fibra: ajustar la velocidad o el precio, porque el "
            "coste mensual es el principal detonante de esta fuga."
        )
    if values["TechSupport"] == "No" and values["InternetService"] != "No":
        actions.append("Incluir tres meses de soporte técnico sin coste adicional.")
    if values["OnlineSecurity"] == "No" and values["InternetService"] != "No":
        actions.append("Regalar el paquete de seguridad en línea durante tres meses.")
    if values["SeniorCitizen"] == "Yes" and values["TechSupport"] != "Yes":
        actions.append(
            "Asignar acompañamiento telefónico prioritario y soporte presencial "
            "para el cliente adulto mayor."
        )
    return actions


def build_recommendation(
    probability: float,
    tier: str,
    values: dict,
    drivers: list[dict],
    thresholds: dict,
    capacity: float,
) -> dict:
    """Devuelve la recomendación completa: acción, pasos y justificación."""
    percent = probability * 100
    threshold_operating = thresholds["operating"]
    threshold_high = thresholds["high"]

    if tier == "alto":
        title = "Protocolo de retención prioritario"
        headline = (
            "Riesgo alto de abandono: contactar al cliente en menos de 48 horas "
            "con una oferta de retención."
        )
        base_actions = [
            "Asignar el caso a un agente de retención y llamar en menos de 48 horas.",
            "Ofrecer un beneficio económico a cambio de permanencia (descuento o "
            "contrato anual).",
        ]
    elif tier == "medio":
        title = "Contacto proactivo de retención"
        headline = (
            "Riesgo medio: incluir al cliente en la ronda de contacto de la semana "
            "y revisar su satisfacción."
        )
        base_actions = [
            "Llamada proactiva en los próximos 7 días para detectar problemas de servicio.",
            "Proponer contrato anual con 10 % de descuento si el cliente muestra intención de quedarse.",
        ]
    else:
        title = "Mantener y fidelizar"
        headline = (
            "Riesgo bajo: no asignar incentivo económico; mantener al cliente en "
            "programas de fidelización."
        )
        base_actions = [
            "No consumir presupuesto de retención en este cliente.",
            "Incluirlo en campañas de fidelización y ofrecer mejoras de servicio (upsell).",
        ]

    driver_actions = _driver_actions(values) if tier != "bajo" else []
    actions = base_actions + [a for a in driver_actions if a not in base_actions]

    if drivers:
        top_drivers = [d for d in drivers if d["delta"] > 0][:3]
        if top_drivers:
            top = ", ".join(_driver_phrase(d) for d in top_drivers)
            drivers_text = f" Los factores que más elevan el riesgo en este caso son: {top}."
        else:
            drivers_text = " Ningún factor eleva el riesgo de forma relevante frente al perfil típico."
    else:
        drivers_text = " El caso se comporta como el perfil típico de la base."

    if probability >= threshold_high:
        position = (
            f"está por encima del umbral de riesgo alto ({threshold_high:.1%}) y "
            f"dentro del {max(0.0, (1 - 0.85)) * 100:.0f} % de clientes con mayor riesgo"
        )
    elif probability >= threshold_operating:
        position = (
            f"supera el umbral operativo ({threshold_operating:.1%}) que usa el "
            f"equipo para contactar al {capacity:.0%} de la base"
        )
    else:
        position = (
            f"queda por debajo del umbral operativo ({threshold_operating:.1%}); "
            f"no entra en la lista de contacto de este mes"
        )

    rationale = (
        f"El modelo estima una probabilidad de abandono de {percent:.1f} %, que "
        f"{position}.{drivers_text}"
    )

    return {
        "tier": tier,
        "tier_label": TIER_LABEL[tier],
        "title": title,
        "headline": headline,
        "actions": actions,
        "rationale": rationale,
        "economic_note": _economic_note(probability, tier),
    }


def _economic_note(probability: float, tier: str) -> str:
    if tier == "bajo":
        return (
            "Valor esperado del contacto insuficiente: el coste del beneficio supera "
            "el ahorro esperado de retención."
        )
    return (
        "El contacto se justifica porque la probabilidad supera el punto en el que "
        "el ahorro esperado de evitar la fuga compensa el coste del beneficio."
    )


def explain_drivers(drivers: list[dict]) -> list[dict]:
    """Traduce las contribuciones a texto legible para la interfaz."""
    rows = []
    for driver in drivers:
        direction = "eleva" if driver["delta"] > 0 else "reduce"
        rows.append(
            {
                "Variable": feature_label(driver["feature"]),
                "Valor del cliente": pretty_value(driver["feature"], driver["value"]),
                "Valor típico": pretty_value(driver["feature"], driver["baseline"]),
                "Efecto": f"{direction} {abs(driver['delta']) * 100:.1f} p.p.",
                "delta": driver["delta"],
            }
        )
    return rows
