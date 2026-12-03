import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Carpeta principal del proyecto (la que está por encima de app_streamlit)
CARPETA = Path(__file__).resolve().parent.parent

# ---------- 1. Cargar el modelo y los datos ----------
modelo = joblib.load(CARPETA / 'models' / 'final_model.pkl')
datos = pd.read_csv(CARPETA / 'data' / 'processed' / 'processed.csv')

# ---------- 2. Título ----------
st.title('🌾 Predictor de cosechas')
st.write('Elige un país y un cultivo, ajusta el clima y los pesticidas, '
         'y el modelo estimará el rendimiento por hectárea.')

# ---------- 3. Datos que mete el usuario ----------
pais = st.selectbox('País', sorted(datos['pais'].unique()))
cultivo = st.selectbox('Cultivo', sorted(datos['cultivo'].unique()))

# Valores por defecto: los datos reales del país elegido (último año disponible)
datos_pais = datos[datos['pais'] == pais].sort_values('anio').iloc[-1]

anio = st.slider('Año', 1990, 2013, 2013)
lluvia = st.slider('Lluvia media anual (mm)', 0, 3500, int(datos_pais['lluvia_mm']))
temp = st.slider('Temperatura media (°C)', 0.0, 32.0, float(datos_pais['temp_media']))
pesticidas = st.number_input('Pesticidas usados en el país (toneladas)',
                             min_value=0.0, value=float(datos_pais['pesticidas_t']))

# ---------- 4. Predecir ----------
if st.button('Predecir cosecha'):
    # El modelo necesita una tabla con las mismas columnas con las que se entrenó
    entrada = pd.DataFrame({
        'pais': [pais],
        'cultivo': [cultivo],
        'anio': [anio],
        'lluvia_mm': [lluvia],
        'temp_media': [temp],
        'pesticidas_t': [pesticidas],
    })

    # El modelo predice en logaritmo -> lo pasamos a hg/ha con expm1
    prediccion = np.expm1(modelo.predict(entrada)[0])

    st.success(f'Rendimiento estimado: **{prediccion:,.0f} hg/ha** '
               f'(≈ {prediccion / 10000:.1f} toneladas por hectárea)')

    # Comparación con lo que ha rendido de verdad ese cultivo en ese país
    historico = datos[(datos['pais'] == pais) & (datos['cultivo'] == cultivo)]
    if len(historico) > 0:
        media = historico['rendimiento'].mean()
        st.write(f'Media histórica de {cultivo} en {pais}: {media:,.0f} hg/ha')
        st.line_chart(historico.set_index('anio')['rendimiento'])
    else:
        st.warning(f'No hay datos históricos de {cultivo} en {pais}. '
                   'La predicción es menos fiable.')
