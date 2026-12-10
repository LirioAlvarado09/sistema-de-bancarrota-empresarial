# Predicción de Bancarrota Empresarial

Este repositorio contiene un sistema de aprendizaje automático para predecir si una empresa va a quebrar basándose en sus métricas financieras históricas.

## Estructura del Proyecto

- `dataset_limpio.csv`: El conjunto de datos preprocesado.
- `best_bankruptcy_model.pkl`: El modelo óptimo guardado con scikit-learn.
- `scaler.pkl`: El objeto de escalado de características.
- `features.pkl`: Listado de características esperadas por el modelo.
- `app.py`: Aplicación web interactiva creada en Streamlit.
- `requirements.txt`: Dependencias del sistema.

## Instrucciones para Ejecución Local

1. Clona este repositorio:
   ```bash
   git clone <TU_REPOSITORIO>
   cd <TU_REPOSITORIO>
   ```

2. Instala las dependencias necesarias:
   ```bash
   pip install -r requirements.txt
   ```

3. Lanza la aplicación de Streamlit:
   ```bash
   streamlit run app.py
   ```
