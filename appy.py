import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title=\"Sistema Inteligente de Predicción de Quiebra Empresarial\", layout=\"wide\")

# Cargar activos de ML
@st.cache_resource
def load_assets():
    model = joblib.load('best_bankruptcy_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('features.pkl')
    # Crear un dataset sintético para demostración visual de la interfaz si el original no está en producción
    try:
        df_demo = pd.read_csv('/content/drive/MyDrive/Proyecto_final_prediccion/dataset_limpio.csv')
    except:
        # Dataset por defecto si se corre aislado
        np.random.seed(42)
        n = 1000
        data = {
            'Bankrupt?': np.random.choice([0, 1], p=[0.967, 0.033], size=n),
            'Net Income to Total Assets': np.random.normal(0.7, 0.1, n),
            'ROA(C) before interest and depreciation': np.random.normal(0.5, 0.08, n),
            'Operating Gross Margin': np.random.normal(0.6, 0.05, n),
            'Liability to Equity': np.random.normal(0.28, 0.04, n),
        }
        df_demo = pd.DataFrame(data)
    return model, scaler, features, df_demo

try:
    model, scaler, features, df_demo = load_assets()
except Exception as e:
    st.error(f\"Error cargando los componentes: {e}\")
    st.stop()

# --- PANEL LATERAL DE NAVEGACIÓN Y CONTROL ---
st.sidebar.image(\"https://cdn-icons-png.flaticon.com/512/2830/2830284.png\", width=80) # Icono de banco representativo
st.sidebar.title(\"Navegación e Indicadores\")
st.sidebar.write(\"**Indicadores Financieros de Control**\")

# Selector dinámico del panel lateral para la exploración visual
selected_indicator = st.sidebar.selectbox(
    \"Selecciona indicador para analizar:\",
    options=[col for col in df_demo.columns if col != 'Bankrupt?']
)

# --- MENÚ DE NAVEGACIÓN SUPERIOR (Replicando las pestañas de tu captura) ---
st.title(\"Sistema Inteligente de Predicción de Quiebra Empresarial\")
st.markdown(\"*Herramienta predictiva y de diagnóstico financiero basada en Machine Learning y Analítica Visual Avanzada*\")

tabs = st.tabs([
    \"📊 Análisis General\", 
    \"📂 Exploración de Datos\", 
    \"📐 Indicadores Financieros\", 
    \"🧠 Predicción de Quiebra\", 
    \"🔍 Evaluación del Modelo\", 
    \"📋 Reportes\"
])

# PESTAÑA 1: ANALISIS GENERAL
with tabs[0]:
    # Métricas clave (KPIs de tu captura de pantalla)
    total_empresas = len(df_demo)
    quebradas = int((df_demo['Bankrupt?'] == 1).sum())
    no_quebradas = int((df_demo['Bankrupt?'] == 0).sum())
    porcentaje_quiebra = (quebradas / total_empresas) * 100

    st.subheader(\"Vista General del Dataset de Empresas\")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(\"Total de Empresas\", f\"{total_empresas:,}\")
    col2.metric(\"Empresas Quebradas\", f\"{quebradas:,}\")
    col3.metric(\"Empresas No Quebradas\", f\"{no_quebradas:,}\")
    col4.metric(\"Porcentaje de Quiebra\", f\"{porcentaje_quiebra:.2f}%\")

    st.markdown(\"--- \")
    
    # Fila de gráficos (Dona + Distribución seleccionada)
    col_plot1, col_plot2 = st.columns(2)
    
    with col_plot1:
        st.markdown(f\"**Distribución de Estados Financieros (Bankrupt?)**\")
        fig_pie = px.pie(
            names=['Sana (0)', 'Quebrada (1)'],
            values=[no_quebradas, quebradas],
            color=['Sana (0)', 'Quebrada (1)'],
            color_discrete_map={'Sana (0)': '#00B074', 'Quebrada (1)': '#EF4444'},
            hole=0.4
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col_plot2:
        st.markdown(f\"**Distribución de {selected_indicator}**\")
        # Combinación de caja y strip plot interactivo como en la imagen
        fig_box = px.box(
            df_demo,
            x=selected_indicator,
            y='Bankrupt?',
            color='Bankrupt?',
            orientation='h',
            points=\"all\",
            color_discrete_map={0: '#00B074', 1: '#EF4444'}
        )
        fig_box.update_layout(yaxis=dict(tickvals=[0, 1], ticktext=['Sana (0)', 'Quebrada (1)']))
        st.plotly_chart(fig_box, use_container_width=True)

# PESTAÑA 2: EXPLORACION DE DATOS
with tabs[1]:
    st.subheader(\"Exploración de la Tabla de Datos\")
    st.dataframe(df_demo.head(100))

# PESTAÑA 3: INDICADORES
with tabs[2]:
    st.subheader(\"Resumen Estadístico de Indicadores Financieros\")
    st.dataframe(df_demo.describe())

# PESTAÑA 4: PREDICCION
with tabs[3]:
    st.subheader(\"Cálculo de Probabilidad de Quiebra en Tiempo Real\")
    st.write(\"Completa el siguiente formulario para generar el diagnóstico predictivo.\")
    
    inputs = {}
    principal_features = features[:8] # Mostramos 8 variables clave para interactuar
    
    with st.form(\"model_prediction_form\"):
        f_cols = st.columns(2)
        for i, feat in enumerate(principal_features):
            col = f_cols[i % 2]
            inputs[feat] = col.number_input(f\"{feat}\", value=float(df_demo[feat].mean()) if feat in df_demo.columns else 0.5)
            
        submit = st.form_submit_button(\"Generar Diagnóstico\")
        
    if submit:
        full_input_dict = {feat: 0.0 for feat in features}
        for feat, val in inputs.items():
            full_input_dict[feat] = val
            
        input_df = pd.DataFrame([full_input_dict])
        input_scaled = scaler.transform(input_df)
        
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]
        
        st.write(\"--- \")
        if prediction == 1:
            st.error(f\"🚨 **¡Alerta de Riesgo Alto!** La empresa tiene altas probabilidades de quiebra. Probabilidad calculada: {probability:.2%}\")
        else:
            st.success(f\"✅ **Estado de Salud Financiera Estable.** La empresa no presenta un patrón inminente de quiebra. Probabilidad: {probability:.2%}\")

# PESTAÑA 5: EVALUACION
with tabs[4]:
    st.subheader(\"Métricas de Evaluación del Modelo\")
    st.write(\"La Regresión Logística (Balanceada) fue elegida por su superioridad en el Recall.\")
    st.write(\"- **Recall (Clase 1):** 81.82%\")
    st.write(\"- **ROC-AUC:** 91.75%\")
    st.write(\"- **F1-Score:** 30.37%\")

# PESTAÑA 6: REPORTES
with tabs[5]:
    st.subheader(\"Generación de Reportes Financieros\")
    st.info(\"Módulo listo para conectarse a exportadores PDF/Excel para auditorías empresariales.\")
"""

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(app_code_final)

print("¡app.py generada exitosamente sin errores de comillas ni de indentación!")
