import streamlit as st
import pandas as pd
from utils.training import train_model, load_model
from utils.plots import plot_real_vs_predicted, plot_feature_importance

st.set_page_config(page_title="Treinamento", layout="wide")

st.title("Treinamento do Modelo de IA")

# Verificar dados
if 'df' not in st.session_state or st.session_state.df is None:
    st.warning("Carregue dados na página de Análise Exploratória primeiro!")
    st.stop()

df = st.session_state.df

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Configurações")
    
    model_type = st.selectbox(
        "Algoritmo:",
        ["RandomForest", "LinearRegression", "LightGBM"],
        help="RandomForest: Robusto\nLinearRegression: Rápido\nLightGBM: Performance"
    )
    
    st.info(f"**Dataset:** {len(df)} registros")
    
    if st.button("Treinar Modelo", type="primary"):
        with st.spinner("Treinando..."):
            try:
                model, metrics = train_model(df, model_type)
                st.session_state.model_trained = True
                st.session_state.metrics = metrics
                st.success("Modelo treinado!")
            except Exception as e:
                st.error(f"Erro: {e}")

with col2:
    if st.session_state.get('model_trained') and 'metrics' in st.session_state:
        metrics = st.session_state.metrics
        
        st.subheader("Métricas de Performance")
        
        col_train, col_test = st.columns(2)
        
        with col_train:
            st.markdown("**Treino**")
            st.metric("MAE", f"{metrics['train']['MAE']:.2f}")
            st.metric("RMSE", f"{metrics['train']['RMSE']:.2f}")
            st.metric("R²", f"{metrics['train']['R²']:.3f}")
        
        with col_test:
            st.markdown("**Teste**")
            st.metric("MAE", f"{metrics['test']['MAE']:.2f}")
            st.metric("RMSE", f"{metrics['test']['RMSE']:.2f}")
            st.metric("R²", f"{metrics['test']['R²']:.3f}")
        
        # Gráficos
        st.subheader("Real vs Predito")
        st.plotly_chart(plot_real_vs_predicted(metrics), width='stretch')
        
        # Importância
        importance_plot = plot_feature_importance(metrics)
        if importance_plot:
            st.subheader("Importância das Variáveis")
            st.plotly_chart(importance_plot, width='stretch')

# Modelo atual
st.markdown("---")
st.subheader("Modelo Salvo")

model_data = load_model()
if model_data:
    st.success(f"Modelo disponível: **{model_data['model_type']}**")
    st.write(f"Features: {', '.join(model_data['features'])}")
else:
    st.info("Nenhum modelo salvo encontrado")