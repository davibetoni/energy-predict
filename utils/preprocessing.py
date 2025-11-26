import pandas as pd
import numpy as np

def preprocess_data(df):
    # Detectar colunas automaticamente
    date_cols = [col for col in df.columns if 'mes' in col.lower() or 'data' in col.lower() or 'date' in col.lower()]
    consumo_cols = [col for col in df.columns if 'consumo' in col.lower() or 'kwh' in col.lower()]
    temp_cols = [col for col in df.columns if 'temp' in col.lower()]
    morador_cols = [col for col in df.columns if 'morador' in col.lower() or 'pessoa' in col.lower()]
    
    # Usar primeira coluna encontrada ou criar padrão
    if date_cols:
        df['mes'] = pd.to_datetime(df[date_cols[0]])
    else:
        # Criar dados sintéticos se não houver coluna de data
        df['mes'] = pd.date_range('2020-01-01', periods=len(df), freq='ME')
    
    if consumo_cols:
        df['consumo_kwh'] = pd.to_numeric(df[consumo_cols[0]], errors='coerce')
    else:
        df['consumo_kwh'] = np.random.normal(300, 50, len(df))
    
    if temp_cols:
        df['temperatura'] = pd.to_numeric(df[temp_cols[0]], errors='coerce')
    else:
        df['temperatura'] = np.random.normal(25, 5, len(df))
    
    if morador_cols:
        df['moradores'] = pd.to_numeric(df[morador_cols[0]], errors='coerce')
    else:
        df['moradores'] = np.random.randint(1, 6, len(df))
    
    # Criar features temporais
    df['ano'] = df['mes'].dt.year
    df['mes_num'] = df['mes'].dt.month
    df['trimestre'] = df['mes'].dt.quarter
    df['estacao'] = df['mes_num'].map({12: 'Verão', 1: 'Verão', 2: 'Verão',
                                      3: 'Outono', 4: 'Outono', 5: 'Outono',
                                      6: 'Inverno', 7: 'Inverno', 8: 'Inverno',
                                      9: 'Primavera', 10: 'Primavera', 11: 'Primavera'})
    
    # Remover valores nulos
    df = df.dropna(subset=['consumo_kwh'])
    df = df.sort_values('mes')
    
    # Converter coluna mes para string para evitar problemas com Arrow
    df['mes_str'] = df['mes'].dt.strftime('%Y-%m-%d')
    
    return df

def create_sample_data():
    """Carregar dados de exemplo do arquivo CSV"""
    try:
        df = pd.read_csv('data/davi_dataset.csv')
        return preprocess_data(df)
    except:
        # Fallback para dados sintéticos se arquivo não existir
        dates = pd.date_range('2020-01-01', '2023-12-01', freq='ME')
        np.random.seed(42)
        
        data = []
        for date in dates:
            base_temp = 20 + 10 * np.sin(2 * np.pi * date.month / 12)
            temp = base_temp + np.random.normal(0, 3)
            moradores = np.random.choice([2, 3, 4], p=[0.4, 0.4, 0.2])
            consumo_base = 200 + moradores * 50
            if temp > 25:
                consumo_base += (temp - 25) * 15
            elif temp < 15:
                consumo_base += (15 - temp) * 10
            consumo = consumo_base + np.random.normal(0, 30)
            
            data.append({
                'mes': date,
                'consumo_kwh': max(consumo, 50),
                'temperatura': temp,
                'moradores': moradores
            })
        
        return pd.DataFrame(data)