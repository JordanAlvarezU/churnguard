"""Casos de prueba precargados de la sección experimental.

Los tres perfiles provienen de filas reales del conjunto de prueba. El valor
esperado se calculó en el entorno de entrenamiento y se usa para verificar la
paridad con el sitio publicado.
"""

PRESETS = [
    {
        "id": "alto",
        "name": "Cliente nuevo, fibra y contrato mensual",
        "description": (
            "Ingresó hace 12 meses, paga 106,70 USD por fibra óptica con streaming y "
            "no tiene soporte técnico ni seguridad contratada. Contrato mes a mes y "
            "pago con cheque electrónico."
        ),
        "values": {
            "gender": "Male",
            "SeniorCitizen": "No",
            "Partner": "No",
            "Dependents": "No",
            "tenure": 12,
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "MonthlyCharges": 106.7,
            "TotalCharges": 1253.9,
        },
        "expected": {"probability": 0.796944, "tier": "alto"},
    },
    {
        "id": "medio",
        "name": "Cliente de dos años sin servicios adicionales",
        "description": (
            "Lleva 20 meses, paga 69,80 USD por fibra óptica, contrato mensual y "
            "transferencia automática. No ha contratado seguridad, respaldo, soporte "
            "ni streaming."
        ),
        "values": {
            "gender": "Female",
            "SeniorCitizen": "No",
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 20,
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Bank transfer (automatic)",
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "MonthlyCharges": 69.8,
            "TotalCharges": 1540.35,
        },
        "expected": {"probability": 0.454031, "tier": "medio"},
    },
    {
        "id": "bajo",
        "name": "Cliente veterano con contrato anual y soporte",
        "description": (
            "Casi cinco años con la empresa, contrato anual, pago con tarjeta "
            "automática y soporte técnico y respaldo contratados. Facturación "
            "electrónica y 94,70 USD mensuales."
        ),
        "values": {
            "gender": "Male",
            "SeniorCitizen": "No",
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 58,
            "Contract": "One year",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Credit card (automatic)",
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "Yes",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "MonthlyCharges": 94.7,
            "TotalCharges": 5430.35,
        },
        "expected": {"probability": 0.100227, "tier": "bajo"},
    },
]
