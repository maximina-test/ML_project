# ML_project
# 🌾 Predicción del rendimiento de cultivos con Machine Learning

Proyecto final del módulo de Machine Learning · Bootcamp de Data Science · The Bridge

**Autor:** [Tu nombre y apellidos]

---

## El problema

Cada año, gobiernos, aseguradoras y agricultores toman decisiones sin saber cuánto va a producir el campo. Este proyecto construye un modelo que **estima el rendimiento de un cultivo** (en hectogramos por hectárea, hg/ha) a partir del país, el cultivo, el año, la lluvia, la temperatura y el uso de pesticidas.

**Usos posibles:**
- **Gobiernos:** anticipar malas cosechas e importar alimentos a tiempo.
- **Aseguradoras agrícolas:** fijar el precio de los seguros según el riesgo.
- **Cooperativas y agricultores:** comparar qué cultivo rinde más con su clima.
- **ONG y FAO:** priorizar la ayuda técnica en los países con menor rendimiento.

---

## Datos

Cuatro fuentes públicas unidas por país y año ([Crop Yield Prediction Dataset · Kaggle](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset)):

| Archivo | Origen | Contenido |
|---|---|---|
| `yield.csv` | FAO | Rendimiento por país, cultivo y año (target) |
| `pesticides.csv` | FAO | Toneladas de pesticidas por país y año |
| `rainfall.csv` | Banco Mundial | Lluvia media anual por país |
| `temp.csv` | Kaggle | Temperatura media por ciudad y año |

**Dataset final:** 15.135 registros · 114 países · 10 cultivos · 1990–2013.

### Problemas de calidad corregidos
- La temperatura venía con hasta 52 ciudades por país → **media por país y año**.
- La lluvia venía como texto, con `'..'` para los datos que faltaban → **convertida a número**.
- Los nombres de país eran distintos entre fuentes (p. ej. *United States of America* / *United States*) → **unificados**, recuperando EE. UU., Rusia y China.
- La versión ya unida de Kaggle (`yield_df.csv`) tiene **15.112 filas duplicadas** de 28.242; la nuestra, **ninguna**.

---

## Metodología

1. **EDA:** distribución del target, rendimiento por cultivo y país, correlaciones de Spearman con p-valores, test de Kruskal-Wallis e intervalos de confianza del 95 %.
2. **Feature engineering:** logaritmo del target (asimetría de 2,1), OneHotEncoder para país y cultivo y StandardScaler para las variables numéricas, todo dentro de un **Pipeline**.
3. **Modelado:** 5 modelos supervisados ajustados con **GridSearchCV** (cv = 3) y separación 80 % / 20 %.
4. **No supervisado:** **KMeans** (k = 4, elegido con el método del codo) para agrupar países con perfiles agrícolas parecidos.

---

## Resultados

| Modelo | R² test | MAE (hg/ha) |
|---|---|---|
| KNN | 0,976 | 5.645 |
| **Random Forest (modelo final)** | **0,968** | **6.689** |
| Gradient Boosting | 0,952 | 9.069 |
| Árbol de Decisión | 0,942 | 8.636 |
| Regresión Lineal | 0,786 | 21.029 |

- **Modelo final: Random Forest.** Explica el 97 % de la variación del rendimiento, con un error medio de unas **0,67 toneladas por hectárea**. KNN tiene un R² algo mayor, pero memoriza el entrenamiento (R² train = 1,00); Random Forest generaliza igual de bien y es interpretable.
- **Variable más importante:** el **tipo de cultivo**, con mucha diferencia. Le siguen pesticidas, temperatura, país y lluvia (correlación, no causalidad).
- **KMeans** separa 4 perfiles de país: fríos y muy productivos, cálidos con poca inversión, tropicales y grandes productores templados.

### Limitaciones
- La lluvia es la media histórica de cada país (igual todos los años) y los pesticidas son el total del país, no los de cada cultivo.
- El split aleatorio mezcla años; una validación más exigente entrenaría con años antiguos y probaría con los recientes.
- Faltan variables como fertilizantes, riego o tipo de suelo.

---

## Estructura del repositorio

```
├── data/
│   ├── raw/            ← datos originales
│   ├── processed/      ← datos unidos y limpios
│   ├── train/          ← datos de entrenamiento
│   └── test/           ← datos de test
├── notebooks/
│   ├── 01_Fuentes.ipynb                  ← carga y unión de las 4 fuentes
│   ├── 02_LimpiezaEDA.ipynb              ← limpieza, EDA y feature engineering
│   └── 03_Entrenamiento_Evaluacion.ipynb ← modelos, métricas e interpretación
├── src/                ← código de los notebooks en archivos .py
├── models/             ← modelos entrenados (final_model.pkl = Random Forest)
├── app_streamlit/
│   ├── app.py          ← demo interactiva
│   └── requirements.txt
├── docs/               ← presentación y figuras
└── README.md
```

---

## Cómo ejecutarlo

1. **Clonar el repositorio** y crear un entorno virtual:
   ```bash
   git clone <url-del-repo>
   cd <nombre-del-repo>
   python3 -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r app_streamlit/requirements.txt
   ```
2. **Ejecutar los notebooks** en orden (01 → 02 → 03) desde la carpeta `notebooks/`.
3. **Lanzar la app de Streamlit:**
   ```bash
   cd app_streamlit
   python3 -m streamlit run app.py
   ```
   Se abre en el navegador. Eliges país y cultivo, ajustas lluvia, temperatura y pesticidas, y la app estima el rendimiento y lo compara con la media histórica.

---

## Tecnologías

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Seaborn · Streamlit · joblib