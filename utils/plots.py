import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def plot_time_series(df):
    fig = px.line(df, x='mes', y='consumo_kwh', 
                 title='Evolução do Consumo ao Longo do Tempo')
    fig.update_layout(height=400)
    return fig

def plot_consumption_temperature(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['mes'], y=df['consumo_kwh'], 
                            mode='lines', name='Consumo (kWh)', yaxis='y'))
    fig.add_trace(go.Scatter(x=df['mes'], y=df['temperatura'], 
                            mode='lines', name='Temperatura (°C)', yaxis='y2'))
    
    fig.update_layout(
        title='Consumo vs Temperatura',
        yaxis=dict(title='Consumo (kWh)', side='left'),
        yaxis2=dict(title='Temperatura (°C)', side='right', overlaying='y'),
        height=400
    )
    return fig

def plot_distribution(df):
    fig = px.histogram(df, x='consumo_kwh', nbins=20, 
                     title='Distribuição do Consumo')
    return fig

def plot_boxplot(df):
    fig = px.box(df, y='consumo_kwh', title='Box Plot - Consumo')
    return fig

def plot_correlation_matrix(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
    plt.title('Matriz de Correlação')
    return fig

def plot_monthly_consumption(df):
    if 'mes_num' not in df.columns:
        return None
    monthly_avg = df.groupby('mes_num')['consumo_kwh'].mean()
    fig = px.bar(x=monthly_avg.index, y=monthly_avg.values,
                title='Consumo Médio por Mês')
    fig.update_xaxes(title='Mês')
    fig.update_yaxes(title='Consumo Médio (kWh)')
    return fig

def plot_seasonal_consumption(df):
    if 'estacao' in df.columns:
        seasonal_avg = df.groupby('estacao')['consumo_kwh'].mean()
        fig = px.bar(x=seasonal_avg.index, y=seasonal_avg.values,
                    title='Consumo Médio por Estação')
        fig.update_yaxes(title='Consumo Médio (kWh)')
        return fig
    return None

def plot_real_vs_predicted(metrics):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=metrics['predictions']['y_train'],
        y=metrics['predictions']['train'],
        mode='markers',
        name='Treino',
        opacity=0.6
    ))
    
    fig.add_trace(go.Scatter(
        x=metrics['predictions']['y_test'],
        y=metrics['predictions']['test'],
        mode='markers',
        name='Teste',
        opacity=0.8
    ))
    
    min_val = min(min(metrics['predictions']['y_train']), min(metrics['predictions']['y_test']))
    max_val = max(max(metrics['predictions']['y_train']), max(metrics['predictions']['y_test']))
    
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Predição Perfeita',
        line=dict(dash='dash', color='red')
    ))
    
    fig.update_layout(
        title='Real vs Predito',
        xaxis_title='Valores Reais (kWh)',
        yaxis_title='Valores Preditos (kWh)',
        height=400
    )
    return fig

def plot_feature_importance(metrics):
    if 'feature_importance' in metrics:
        importance_df = pd.DataFrame(
            list(metrics['feature_importance'].items()),
            columns=['Feature', 'Importância']
        ).sort_values('Importância', ascending=True)
        
        fig = px.bar(importance_df, x='Importância', y='Feature', 
                   orientation='h', title='Importância das Features')
        return fig
    return None

def plot_future_predictions(df, df_previsoes):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['mes'],
        y=df['consumo_kwh'],
        mode='lines+markers',
        name='Histórico',
        line=dict(color='blue')
    ))
    
    fig.add_trace(go.Scatter(
        x=df_previsoes['mes'],
        y=df_previsoes['previsao_kwh'],
        mode='lines+markers',
        name='Previsões',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title='Histórico vs Previsões Futuras',
        xaxis_title='Data',
        yaxis_title='Consumo (kWh)',
        height=400
    )
    return fig