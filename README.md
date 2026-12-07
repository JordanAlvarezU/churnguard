# ChurnGuard

**Sistema web de predicción de abandono de clientes (churn) para una empresa de telecomunicaciones, desarrollado con las seis fases de CRISP-ML(Q).**

Proyecto final de **Tecnologías Emergentes I** · Unidad 4: Fundamentos de Machine Learning
Autor: **Jordan Rolando Alvarez Romay**

> **Demo pública:** [jordanalvarezu-churnguard-app-n8b3dk.streamlit.app](https://jordanalvarezu-churnguard-app-n8b3dk.streamlit.app)
> **Repositorio:** [github.com/JordanAlvarezU/churnguard](https://github.com/JordanAlvarezU/churnguard)
>
> La aplicación no simula resultados: carga el modelo entrenado (`models/churn_model.joblib`) y calcula cada probabilidad con el mismo pipeline que se usó en entrenamiento.

---

## 1. El problema

La empresa pierde clientes cada mes. El equipo de retención solo puede contactar a una parte de la base, así que repartir descuentos sin criterio desperdicia presupuesto: se premia a clientes que se iban a quedar y se descuida a quienes realmente están en riesgo.

**Decisión que apoya el sistema:** a qué clientes contactar este mes, con qué prioridad y qué acción de retención ofrecer.

**Criterios de éxito definidos antes de modelar:**

| Criterio | Umbral | Resultado en prueba | Estado |
|---|---|---|---|
| AUC-ROC | ≥ 0,820 | **0,841** | Cumple |
| Recall contactando al 30 % de mayor riesgo | ≥ 60 % | **64,4 %** | Cumple |
| Precisión en la lista de contacto | ≥ 45 % | **56,5 %** | Cumple |
| Lift frente a contactar al azar | ≥ 2,0× | **2,13×** | Cumple |

---

## 2. Datos

- **Dataset:** Telco Customer Churn (IBM / Kaggle), 7 043 clientes × 21 columnas.
- **Variable objetivo:** `Churn` (26,54 % de abandono; desbalance moderado).
- **Predictores:** 19 variables de perfil, servicios, contrato y facturación.
- **Integridad:** el archivo se verifica con SHA-256 (`16320c9c…e3055e91`) antes de entrenar.
- **Limpieza:** 11 celdas vacías en `TotalCharges`; todas corresponden a clientes con `tenure = 0`, por lo que se imputan a 0 con una regla documentada. `SeniorCitizen` se normaliza de 0/1 a `No`/`Yes`.
- **Partición:** 80/20 estratificada, semilla 42 → 5 634 entrenamiento / 1 409 prueba.

El sitio incluye el diccionario completo de las 21 variables, su tipo, rango y tratamiento.

---

## 3. Las seis fases y su control de calidad

| Fase | Qué se hizo | Control de calidad verificable |
|---|---|---|
| **1. Problema y datos** | Se definió la decisión, la métrica de negocio y el criterio de éxito antes de ver resultados. | Dataset con hash verificado, diccionario completo y criterios congelados antes del modelado. |
| **2. Preparación** | Limpieza justificada, codificación one-hot y escalado dentro de un `Pipeline`; la partición se hace antes de ajustar cualquier transformación. | 0 nulos, 46 predictores codificados, sin fuga de información (el escalador se ajusta solo con entrenamiento). |
| **3. Modelo** | Comparación de regresión logística, Random Forest y Gradient Boosting con validación cruzada de 5 folds; calibración isotónica del ganador. | La regresión logística obtuvo el mejor AUC (0,8460) y se calibró: Brier bajó de 0,1653 a 0,1354. Semilla y parámetros registrados. |
| **4. Evaluación** | Métricas sobre el 20 % no visto, umbral operativo por capacidad (30 %), matriz de confusión y análisis de coste. | Todos los criterios se cumplen; resultados reproducibles desde `models/metrics.json`. |
| **5. Despliegue** | App Streamlit con formulario real, tres casos precargados y explicación local. | Pruebas automáticas comparan las probabilidades de los casos con el entorno de entrenamiento (tolerancia 1e-4). |
| **6. Monitoreo** | Nueve indicadores con línea base, umbral y acción; protocolo de reentrenamiento y riesgos éticos. | Deriva medida con PSI > 0,25; reentrenamiento obligatorio si AUC < 0,78 o recall < 55 %. |

### Comparación de modelos (validación cruzada, 5 folds)

| Modelo | AUC-ROC | PR-AUC | Recall @ 30 % | Brier |
|---|---|---|---|---|
| **Regresión logística (elegida)** | **0,8460** | **0,6601** | 0,6676 | 0,1653 |
| Random Forest | 0,8452 | 0,6542 | 0,6682 | 0,1498 |
| Gradient Boosting | 0,8435 | 0,6529 | 0,6629 | 0,1366 |

La regresión logística gana por AUC y por interpretabilidad; la calibración isotónica corrige la sobreconfianza de sus probabilidades sin cambiar el orden de riesgo.

### Resultados en el conjunto de prueba (n = 1 409)

- AUC-ROC **0,841** · PR-AUC **0,628** · Brier **0,139**
- Matriz de confusión con umbral 0,369: **847** verdaderos negativos, **188** falsos positivos, **130** falsos negativos, **244** verdaderos positivos.
- Se contacta al **30,7 %** de la base y se detecta al **64,4 %** de quienes abandonan.
- **Coste:** 87 400 USD con la política del modelo frente a 224 400 USD sin hacer nada (ahorro esperado 137 000 USD; ROI 1,57×), bajo supuestos explícitos de 50 USD por contacto y 600 USD de margen perdido por fuga.

---

## 4. Sección experimental (25 puntos)

La página **Probar el modelo** permite:

1. **Elegir uno de tres casos precargados**, todos clientes reales del conjunto de prueba, con resultados distintos: riesgo alto, medio y bajo.
2. **Editar cualquiera de las 19 variables** en un formulario organizado en tres pestañas.
3. **Obtener una predicción real** del artefacto entrenado: probabilidad calibrada, nivel de riesgo y posición frente al umbral operativo.
4. **Recibir una recomendación concreta**: prioridad de contacto, oferta sugerida y acciones específicas según los factores del caso.
5. **Ver la explicación local**: contribución de cada variable calculada con el propio modelo (sustitución por el valor típico de entrenamiento).
6. **Comprobar la paridad**: la app muestra la probabilidad esperada y la diferencia frente al entorno de entrenamiento; las pruebas automáticas fallan si supera 1e-4.

Probabilidades de referencia de los tres casos: **79,69 %**, **45,40 %** y **10,02 %**.

---

## 5. Estructura del proyecto

```
ProyectoFinal/
├── app.py                      # Entrada de Streamlit y navegación
├── requirements.txt            # Dependencias fijadas
├── assets/logo.svg             # Identidad visual
├── .streamlit/config.toml      # Tema y configuración del servidor
├── data/
│   ├── raw/                    # CSV original verificable
│   └── processed/              # train.csv, test.csv, test_scored.csv
├── models/
│   ├── churn_model.joblib      # Pipeline calibrado listo para producción
│   ├── metrics.json            # Métricas reales de CV y prueba
│   └── model_metadata.json     # Parámetros, umbrales, importancias, versiones
├── reports/figures/            # 10 figuras generadas por la evaluación
├── docs/                       # Enunciado original del proyecto
├── src/
│   ├── config.py               # Única fuente de verdad (rutas, features, costes)
│   ├── data/load_data.py       # Descarga, hash y limpieza
│   ├── features/build_features.py  # Pipeline y candidatos
│   ├── models/
│   │   ├── train.py            # Entrenamiento, comparación y calibración
│   │   ├── evaluate.py         # Figuras y métricas
│   │   ├── predictor.py        # Inferencia y validación
│   │   ├── recommend.py        # Niveles de riesgo y acciones
│   │   └── explain.py          # Importancia global y explicación local
│   └── app/
│       ├── components/         # Sistema de diseño y carga con caché
│       ├── pages/              # Las siete páginas del sitio
│       └── presets.py          # Casos reales precargados
└── tests/                      # 32 pruebas automáticas
```

---

## 6. Instalación y ejecución

Requisitos: **Python 3.11+** (probado con 3.14.5) y Git.

```powershell
# 1. Clonar el repositorio
git clone https://github.com/JordanAlvarezU/churnguard.git
cd churnguard

# 2. Crear y activar el entorno virtual (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la aplicación
streamlit run app.py
```

La app queda disponible en `http://localhost:8501`.

### Reproducir el modelo desde cero

```powershell
# Descarga y verifica el dataset, entrena, compara, calibra y evalúa (~1 min)
python -m src.models.train

# Regenera las 10 figuras de la sección de evaluación
python -m src.models.evaluate

# Ejecuta las 32 pruebas (calidad de datos, artefactos, paridad, recomendaciones)
pytest -q
```

El entrenamiento es determinista con `random_state = 42`: vuelve a producir las mismas métricas y los mismos umbrales.

---

## 7. Despliegue

La aplicación no necesita variables de entorno ni secretos: todos los artefactos están versionados en el repositorio.

### Streamlit Community Cloud (despliegue actual)

La app está publicada en <https://jordanalvarezu-churnguard-app-n8b3dk.streamlit.app>, conectada a la rama `main` del repositorio con esta configuración:

| Parámetro | Valor |
|---|---|
| Repositorio | `JordanAlvarezU/churnguard` |
| Rama | `main` |
| Main file path | `app.py` |
| Python | 3.14 |

Para replicarlo desde cero:

1. Subir el proyecto a un repositorio público de GitHub.
2. En [share.streamlit.io](https://share.streamlit.io), crear una app nueva y seleccionar el repositorio.
3. Indicar `app.py` como *main file* y elegir la versión de Python disponible.
4. Desplegar. La primera carga instala `requirements.txt` y arranca la app.
5. Verificar en una ventana de incógnito: navegación, las siete páginas, una predicción y la paridad mostrada.

### Alternativa: Hugging Face Spaces

Crear un Space con SDK **Streamlit**, subir el repositorio y dejar `app.py` en la raíz. El Space instala `requirements.txt` automáticamente.

> Nota de compatibilidad: el modelo se serializó con scikit-learn 1.9.1 y esa versión está fijada en `requirements.txt`. Si se cambia la versión de scikit-learn, hay que reentrenar (`python -m src.models.train`) para evitar avisos de deserialización.

> Nota sobre Hugging Face: en diciembre de 2026 la API rechaza crear Spaces con SDK `streamlit` o `docker` en hardware gratuito (responde `402 Payment Required`); por eso la demo quedó en Streamlit Community Cloud.

---

## 8. Ética y privacidad

- El modelo **no usa** nombres, direcciones ni datos de pago; el identificador `customerID` se excluye del entrenamiento.
- La probabilidad de abandono es información sensible: el sistema prioriza una **acción de retención**, nunca se usa para negar servicio, subir precios o manipular.
- La oferta final la decide una persona; el agente puede corregir la recomendación y debe registrar el motivo.
- Antes de operar se debe auditar la tasa de contacto y de oferta por subgrupo (género, adulto mayor) para detectar trato desigual.
- La página de monitoreo documenta estos riesgos, los umbrales de reentrenamiento y el registro de versiones.

---

## 9. Créditos

- Dataset: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), IBM / Kaggle.
- Metodología: CRISP-ML(Q) — Studer et al., *Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology* (2021).
- Curso: Tecnologías Emergentes I, Unidad 4.
