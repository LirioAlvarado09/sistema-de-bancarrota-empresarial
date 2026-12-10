import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Predicción de Bancarrota", layout="centered")

st.title("📊 Clasificador y Predictor de Bancarrota Empresarial")
st.write("Introduce los indicadores financieros de la empresa para evaluar su riesgo de quiebra.")

# Cargar el modelo, scaler y las columnas
@st.cache_resource
def load_assets():
    model = joblib.load('best_bankruptcy_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('features.pkl')
    return model, scaler, features

try:
    model, scaler, features = load_assets()
    st.success("¡Modelo y Scaler cargados con éxito!")
except Exception as e:
    st.error(f"Error al cargar los archivos del modelo: {e}")
    st.stop()

st.subheader("Parámetros Financieros")

# Crear dinámicamente campos numéricos para las variables principales
# Para facilitar, tomaremos las primeras 6 características clave, el resto las rellenaremos con la media
inputs = {}
principal_features = features[:6] 

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    for i, feat in enumerate(principal_features):
        col = col1 if i % 2 == 0 else col2
        inputs[feat] = col.number_input(f"{feat}", value=0.0, step=0.01)
    
    submit = st.form_submit_button("Predecir Estado Financiero")

if submit:
    # Crear un vector completo con el resto de las variables en 0 o promedios para poder usar el scaler
    full_input_dict = {feat: 0.0 for feat in features}
    for feat, val in inputs.items():
        full_input_dict[feat] = val
        
    input_df = pd.DataFrame([full_input_dict])
    
    # Dependiendo del modelo seleccionado, puede requerir escalado (por ejemplo, Regresión Logística)
    # Aplicamos el scaler entrenado sobre los datos de entrada
    input_scaled = scaler.transform(input_df)
    
    # Predicción
    # Si el modelo guardado es árbol o random forest, podría usarse directamente sin escalar,
    # pero para consistencia usamos la representación escalada si el modelo se entrenó así.
    try:
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]
    except:
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        
    st.write("--- ")
    if prediction == 1:
        st.error(f"🚨 **¡Alerta de Riesgo!** La empresa tiene altas probabilidades de quiebra. Probabilidad calculada: {probability:.2%}")
    else:
        st.success(f"✅ **Estado Financiero Estable.** La empresa no presenta riesgo inminente de quiebra. Probabilidad de quiebra: {probability:.2%}")
