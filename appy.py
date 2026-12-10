import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import BytesIO
 
# Configuración de diseño ancho para la aplicación
st.set_page_config(page_title="Sistema Inteligente de Predicción de Quiebra Empresarial", layout="wide")

# Función para cargar los recursos entrenados del modelo
@st.cache_resource
def load_assets():
    model = joblib.load('best_bankruptcy_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('features.pkl')
    
    # Intentar cargar el dataset real para las estadísticas. Si no se encuentra, genera uno de muestra.
    try:
        df_demo = pd.read_csv('dataset_limpio.csv')
    except:
        np.random.seed(42)
        n = 6820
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
    st.error(f"Error al cargar los componentes del modelo: {e}")
    st.stop()

# --- PANEL LATERAL DE NAVEGACIÓN Y CONTROL ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2830/2830284.png", width=80)
st.sidebar.title("Navegación e Indicadores")
st.sidebar.write("**Indicadores Financieros de Control**")

# Menú interactivo lateral para cambiar variables de análisis gráfico
selected_indicator = st.sidebar.selectbox(
    "Selecciona indicador para analizar:",
    options=[col for col in df_demo.columns if col != 'Bankrupt?']
)

# --- PANEL PRINCIPAL ---
st.title("Sistema Inteligente de Predicción de Quiebra Empresarial")
st.markdown("*Herramienta predictiva y de diagnóstico financiero basada en Machine Learning y Analítica Visual Avanzada*")

tabs = st.tabs([
    "📊 Análisis General",
    "📂 Exploración de Datos",
    "📐 Indicadores Financieros",
    "🧠 Predicción de Quiebra",
    "🔍 Evaluación del Modelo",
    "📋 Reportes"
])

# PESTAÑA 1: ANALISIS GENERAL (KPIs y Gráficos)
with tabs[0]:
    total_empresas = len(df_demo)
    quebradas = int((df_demo['Bankrupt?'] == 1).sum())
    no_quebradas = int((df_demo['Bankrupt?'] == 0).sum())
    porcentaje_quiebra = (quebradas / total_empresas) * 100

    st.subheader("Vista General del Dataset de Empresas")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total de Empresas", f"{total_empresas:,}")
    col2.metric("Empresas Quebradas", f"{quebradas:,}")
    col3.metric("Empresas No Quebradas", f"{no_quebradas:,}")
    col4.metric("Porcentaje de Quiebra", f"{porcentaje_quiebra:.2f}%")

    st.markdown("--- ")

    col_plot1, col_plot2 = st.columns(2)

    with col_plot1:
        st.markdown("**Distribución de Estados Financieros (Bankrupt?)**")
        fig_pie = px.pie(
            names=['Sana (0)', 'Quebrada (1)'],
            values=[no_quebradas, quebradas],
            color=['Sana (0)', 'Quebrada (1)'],
            color_discrete_map={'Sana (0)': '#00B074', 'Quebrada (1)': '#EF4444'},
            hole=0.4
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_plot2:
        st.markdown(f"**Distribución de {selected_indicator}**")
        fig_box = px.box(
            df_demo,
            x=selected_indicator,
            y='Bankrupt?',
            color='Bankrupt?',
            orientation='h',
            points="all",
            color_discrete_map={0: '#00B074', 1: '#EF4444'}
        )
        fig_box.update_layout(yaxis=dict(tickvals=[0, 1], ticktext=['Sana (0)', 'Quebrada (1)']))
        st.plotly_chart(fig_box, use_container_width=True)

# PESTAÑA 2: EXPLORACION DE DATOS
with tabs[1]:
    st.subheader("Exploración de la Tabla de Datos")
    st.dataframe(df_demo.head(100))

# PESTAÑA 3: INDICADORES
with tabs[2]:
    st.subheader("Resumen Estadístico de Indicadores Financieros")
    st.dataframe(df_demo.describe())

# PESTAÑA 4: PREDICCION DE QUIEBRA
with tabs[3]:
    st.subheader("Cálculo de Probabilidad de Quiebra en Tiempo Real")
    st.write("Completa el siguiente formulario para generar el diagnóstico predictivo.")

    inputs = {}
    principal_features = features[:8]

    with st.form("model_prediction_form"):
        f_cols = st.columns(2)
        for i, feat in enumerate(principal_features):
            col = f_cols[i % 2]
            inputs[feat] = col.number_input(f"{feat}", value=float(df_demo[feat].mean()) if feat in df_demo.columns else 0.5)

        submit = st.form_submit_button("Generar Diagnóstico")

    if submit:
        full_input_dict = {feat: 0.0 for feat in features}
        for feat, val in inputs.items():
            full_input_dict[feat] = val

        input_df = pd.DataFrame([full_input_dict])
        input_scaled = scaler.transform(input_df)

        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        st.write("--- ")
        if prediction == 1:
            st.error(f"🚨 **¡Alerta de Riesgo Alto!** La empresa tiene altas probabilidades de quiebra. Probabilidad calculada: {probability:.2%}")
        else:
            st.success(f"✅ **Estado de Salud Financiera Estable.** La empresa no presenta un patrón inminente de quiebra. Probabilidad: {probability:.2%}")

# PESTAÑA 5: EVALUACION DEL MODELO
with tabs[4]:
    st.subheader("Métricas de Evaluación del Modelo")
    st.write("La Regresión Logística (Balanceada) fue elegida por su superioridad en el Recall.")
    st.write("- **Recall (Clase 1 - Quiebra):** 81.82%")
    st.write("- **ROC-AUC:** 91.75%")
    st.write("- **F1-Score:** 30.37%")

# PESTAÑA 6: REPORTES
with tabs[5]:

    st.subheader("Generación de Reportes Financieros")

    st.write(
        "Genera y descarga un reporte con información financiera "
        "y estadísticas de las empresas del dataset."
    )

    # Métricas generales
    total_empresas = len(df_demo)
    quebradas = int((df_demo['Bankrupt?'] == 1).sum())
    no_quebradas = int((df_demo['Bankrupt?'] == 0).sum())
    porcentaje_quiebra = (quebradas / total_empresas * 100) if total_empresas else 0

    st.markdown("### Resumen financiero")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total de empresas", f"{total_empresas:,}")
    col2.metric("Empresas quebradas", f"{quebradas:,}")
    col3.metric("Empresas no quebradas", f"{no_quebradas:,}")
    col4.metric("Porcentaje de quiebra", f"{porcentaje_quiebra:.2f}%")

    st.markdown("---")

    # Preparar información del reporte
    resumen = pd.DataFrame({
        "Indicador": [
            "Total de empresas",
            "Empresas quebradas",
            "Empresas no quebradas",
            "Porcentaje de quiebra"
        ],
        "Resultado": [
            total_empresas,
            quebradas,
            no_quebradas,
            f"{porcentaje_quiebra:.2f}%"
        ]
    })

    # Estadísticas de indicadores financieros
    estadisticas = df_demo.describe().T.reset_index()
    estadisticas.rename(columns={"index": "Indicador financiero"}, inplace=True)

    # Crear archivo Excel
    excel = BytesIO()

    with pd.ExcelWriter(excel, engine="openpyxl") as writer:

        resumen.to_excel(
            writer,
            sheet_name="Resumen General",
            index=False
        )

        estadisticas.to_excel(
            writer,
            sheet_name="Indicadores Financieros",
            index=False
        )

        df_demo.to_excel(
            writer,
            sheet_name="Datos de Empresas",
            index=False
        )

    st.success("El reporte financiero está listo para descargarse.")

    st.download_button(
        label="📥 Descargar Reporte Financiero en Excel",
        data=excel.getvalue(),
        file_name="Reporte_Financiero_Empresas.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
