import streamlit as st
import pandas as pd
import numpy as np
from utils.training import load_model, predict
from utils.plots import plot_future_predictions

st.set_page_config(page_title="Previsão", layout="wide")

st.title("Previsões de Consumo")

# Carregar modelo
model_data = load_model()

if not model_data:
    st.warning("Nenhum modelo encontrado. Treine um modelo primeiro!")
    st.stop()

st.success(f"Modelo carregado: **{model_data['model_type']}**")

# Verificar dados históricos
if 'df' not in st.session_state or st.session_state.df is None:
    st.warning("Carregue dados históricos na Análise Exploratória!")
    st.stop()

df = st.session_state.df

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Previsão Individual")
    
    mes = st.date_input(
        "Mês:",
        value=pd.Timestamp.now() + pd.DateOffset(months=1)
    )
    
    temp = st.number_input(
        "Temperatura (°C):",
        min_value=0.0,
        max_value=50.0,
        value=25.0,
        step=0.5
    )
    
    moradores = st.number_input(
        "Moradores:",
        min_value=1,
        max_value=10,
        value=3,
        step=1
    )
    
    if st.button("Prever", type="primary"):
        try:
            previsao = predict(model_data, mes, temp, moradores)
            st.session_state.previsao = previsao
            st.session_state.previsao_params = {
                'mes': mes, 'temp': temp, 'moradores': moradores
            }
        except Exception as e:
            st.error(f"Erro: {e}")

with col2:
    if 'previsao' in st.session_state:
        st.subheader("Resultado")
        
        # Resultado principal
        st.markdown(f"""
        <div style="background: linear-gradient(90deg, #1f77b4, #17a2b8); 
                    color: white; padding: 2rem; border-radius: 1rem; 
                    text-align: center; margin: 1rem 0;">
            <h2 style="margin: 0;">{st.session_state.previsao:.1f} kWh</h2>
            <p style="margin: 0.5rem 0 0 0;">
                {st.session_state.previsao_params['mes'].strftime('%B/%Y')}
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Contexto
        params = st.session_state.previsao_params
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            st.metric("Temperatura", f"{params['temp']:.1f}°C")
        with col_b:
            st.metric("Moradores", f"{params['moradores']}")
        with col_c:
            st.metric("Mês", f"{params['mes'].month}")
        
        # Comparação
        st.subheader("Comparação")
        
        consumo_medio = df['consumo_kwh'].mean()
        consumo_std = df['consumo_kwh'].std()
        
        if st.session_state.previsao > consumo_medio + consumo_std:
            categoria = "Alto"
        elif st.session_state.previsao < consumo_medio - consumo_std:
            categoria = "Baixo"
        else:
            categoria = "Normal"
        
        col_x, col_y, col_z = st.columns(3)
        with col_x:
            st.metric("Média Histórica", f"{consumo_medio:.1f} kWh")
        with col_y:
            st.metric("Categoria", categoria)
        with col_z:
            diferenca = ((st.session_state.previsao - consumo_medio) / consumo_medio) * 100
            st.metric("Diferença", f"{diferenca:+.1f}%")

# Previsões futuras
st.markdown("---")
st.subheader("Previsões Futuras (12 meses)")

if st.button("Gerar Previsões"):
    # Próximos 12 meses
    future_dates = pd.date_range(
        start=df['mes'].max() + pd.DateOffset(months=1),
        periods=12,
        freq='ME'
    )
    
    # Valores médios
    temp_media = df['temperatura'].mean()
    moradores_medio = int(df['moradores'].mode()[0])
    
    previsoes_futuras = []
    for date in future_dates:
        # Temperatura sazonal
        temp_sazonal = temp_media + 5 * np.sin(2 * np.pi * date.month / 12)
        
        prev = predict(model_data, date, temp_sazonal, moradores_medio)
        previsoes_futuras.append({
            'mes': date,
            'previsao_kwh': prev,
            'temperatura_estimada': temp_sazonal,
            'moradores': moradores_medio
        })
    
    df_previsoes = pd.DataFrame(previsoes_futuras)
    
    # Gráfico
    st.plotly_chart(
        plot_future_predictions(df, df_previsoes), 
        width='stretch'
    )
    
    # Tabela
    st.subheader("Tabela de Previsões")
    df_previsoes['mes_ano'] = df_previsoes['mes'].dt.strftime('%m/%Y')
    df_display = df_previsoes[['mes_ano', 'previsao_kwh', 'temperatura_estimada']].copy()
    df_display.columns = ['Mês/Ano', 'Previsão (kWh)', 'Temp. (°C)']
    df_display['Previsão (kWh)'] = df_display['Previsão (kWh)'].round(1)
    df_display['Temp. (°C)'] = df_display['Temp. (°C)'].round(1)
    
    st.dataframe(df_display, width='stretch')