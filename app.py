import streamlit as st
import pandas as pd
import numpy as np
from utils.preprocessing import preprocess_data, create_sample_data
from utils.plots import *

st.set_page_config(page_title="Análise Exploratória", layout="wide")

st.title("Análise Exploratória dos Dados")

# Upload de dados
st.sidebar.subheader("Carregar Dados")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV/XLSX", 
    type=["csv", "xlsx"],
    help="Arquivo com colunas: mes, consumo_kwh, temperatura, moradores"
)

if st.sidebar.button("Usar Dados de Exemplo"):
    st.session_state.df = create_sample_data()
    st.sidebar.success("Dados carregados!")

if uploaded_file:
    try:
        if uploaded_file.name.endswith('.csv'):
            df_raw = pd.read_csv(uploaded_file)
        else:
            df_raw = pd.read_excel(uploaded_file)
        
        st.session_state.df = preprocess_data(df_raw)
        st.sidebar.success(f"Carregado: {len(st.session_state.df)} registros")
    except Exception as e:
        st.sidebar.error(f"Erro: {e}")

# Verificar dados
if 'df' not in st.session_state or st.session_state.df is None:
    st.warning("Carregue dados para começar a análise!")
    st.stop()

df = st.session_state.df

# Resumo dos dados
col1, col2 = st.columns(2)

with col1:
    st.subheader("Amostra dos Dados")
    # Converter timestamps para string para exibição
    df_display = df.copy()
    if 'mes' in df_display.columns:
        df_display['mes'] = df_display['mes'].dt.strftime('%Y-%m-%d')
    st.dataframe(df_display.head())
    
    st.subheader("Estatísticas")
    st.dataframe(df.select_dtypes(include=['number']).describe())

with col2:
    st.subheader("Informações")
    st.write(f"**Registros:** {len(df)}")
    st.write(f"**Período:** {df['mes'].min().strftime('%m/%Y')} a {df['mes'].max().strftime('%m/%Y')}")
    st.write(f"**Consumo médio:** {df['consumo_kwh'].mean():.1f} kWh")
    st.write(f"**Temperatura média:** {df['temperatura'].mean():.1f}°C")
    
    st.subheader("Valores Ausentes")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        st.success("Sem valores ausentes!")
    else:
        missing_df = pd.DataFrame(missing[missing > 0], columns=['Valores Ausentes'])
        st.dataframe(missing_df)

# Visualizações
st.subheader("Visualizações")

tab1, tab2, tab3 = st.tabs(["Série Temporal", "Distribuições", "Sazonalidade"])

with tab1:
    st.plotly_chart(plot_time_series(df), width='stretch')
    st.plotly_chart(plot_consumption_temperature(df), width='stretch')

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_distribution(df), width='stretch')
    with col2:
        st.plotly_chart(plot_boxplot(df), width='stretch')

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        monthly_plot = plot_monthly_consumption(df)
        if monthly_plot:
            st.plotly_chart(monthly_plot, width='stretch')
    with col2:
        seasonal_plot = plot_seasonal_consumption(df)
        if seasonal_plot:
            st.plotly_chart(seasonal_plot, width='stretch')