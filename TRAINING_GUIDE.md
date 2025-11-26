# Guia Detalhado do Módulo Training.py

Este documento explica o funcionamento de cada passo do módulo `utils/training.py`, responsável pelo treinamento e predição dos modelos de Machine Learning.

## Visão Geral

O módulo training.py implementa um pipeline completo de ML com:
- Preparação de features
- Treinamento de 3 algoritmos diferentes
- Avaliação com múltiplas métricas
- Persistência de modelos
- Sistema de predições

## Função `train_model(df, model_type="RandomForest")`

### **Passo 1: Preparação das Features**
```python
feature_cols = ["mes_num", "ano", "temperatura", "moradores", "trimestre"]
available_features = [col for col in feature_cols if col in df.columns]
```
- **Objetivo:** Define quais variáveis serão usadas para treinar o modelo
- **Features utilizadas:**
  - `mes_num`: Mês numérico (1-12) para capturar sazonalidade
  - `ano`: Ano para tendências temporais
  - `temperatura`: Temperatura média do mês
  - `moradores`: Número de pessoas na residência
  - `trimestre`: Trimestre do ano (1-4) para sazonalidade adicional
- **Flexibilidade:** Usa apenas features disponíveis no dataset

### **Passo 2: Separação de Variáveis**
```python
X = df[available_features]  # Variáveis independentes
y = df["consumo_kwh"]       # Variável dependente (target)
```
- **X (Features):** Dados de entrada que o modelo usará para aprender
- **y (Target):** Valor que queremos prever (consumo de energia)

### **Passo 3: Divisão Treino/Teste**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
- **Proporção:** 80% treino / 20% teste
- **random_state=42:** Garante reprodutibilidade dos resultados
- **Objetivo:** Avaliar performance em dados não vistos durante o treino

### **Passo 4: Seleção do Algoritmo**
```python
if model_type == "LinearRegression":
    model = LinearRegression()
elif model_type == "LightGBM":
    model = lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
else:  # RandomForest (padrão)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
```

**Algoritmos Disponíveis:**

1. **Random Forest (Padrão)**
   - Ensemble de árvores de decisão
   - Robusto a overfitting
   - Bom para relações não-lineares

2. **Linear Regression**
   - Modelo linear simples
   - Rápido e interpretável
   - Assume relação linear entre features e target

3. **LightGBM**
   - Gradient Boosting otimizado
   - Alta performance
   - Eficiente para grandes datasets

### **Passo 5: Treinamento**
```python
model.fit(X_train, y_train)
```
- **Processo:** O modelo aprende padrões nos dados de treino
- **Objetivo:** Minimizar erro entre predições e valores reais

### **Passo 6: Predições**
```python
train_preds = model.predict(X_train)  # Predições no treino
test_preds = model.predict(X_test)    # Predições no teste
```
- **Train predictions:** Para avaliar overfitting
- **Test predictions:** Para avaliar generalização

### **Passo 7: Cálculo de Métricas**
```python
metrics = {
    "train": {
        "MAE": mean_absolute_error(y_train, train_preds),
        "RMSE": np.sqrt(mean_squared_error(y_train, train_preds)),
        "R²": r2_score(y_train, train_preds)
    },
    "test": {
        "MAE": mean_absolute_error(y_test, test_preds),
        "RMSE": np.sqrt(mean_squared_error(y_test, test_preds)),
        "R²": r2_score(y_test, test_preds)
    }
}
```

**Métricas Explicadas:**

- **MAE (Mean Absolute Error):**
  - Erro médio absoluto em kWh
  - Mais fácil de interpretar
  - Menos sensível a outliers

- **RMSE (Root Mean Square Error):**
  - Raiz do erro quadrático médio
  - Penaliza erros grandes
  - Mesma unidade do target (kWh)

- **R² (Coefficient of Determination):**
  - Percentual da variância explicada
  - Varia de 0 a 1 (1 = perfeito)
  - Indica qualidade do ajuste

### **Passo 8: Importância das Features**
```python
if hasattr(model, 'feature_importances_'): 
    metrics["feature_importance"] = dict(zip(available_features, model.feature_importances_))
elif hasattr(model, 'coef_'):
    metrics["feature_importance"] = dict(zip(available_features, abs(model.coef_)))
```
- **Random Forest/LightGBM:** Usa `feature_importances_`
- **Linear Regression:** Usa coeficientes absolutos
- **Objetivo:** Identificar quais variáveis mais influenciam o consumo

### **Passo 9: Persistência do Modelo**
```python
model_data = {
    'model': model,
    'features': available_features,
    'model_type': model_type
}

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model_data, f)
```
- **Salva:** Modelo treinado + metadados
- **Localização:** `models/model.pkl`
- **Formato:** Pickle (serialização Python)

## Função `load_model()`

```python
def load_model():
    try:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except:
        return None
```
- **Objetivo:** Carregar modelo previamente treinado
- **Retorno:** Dicionário com modelo e metadados ou None se falhar

## Função `predict(model_data, mes, temp, moradores)`

### **Passo 1: Validação**
```python
if not model_data:
    return None
```
- Verifica se modelo foi carregado corretamente

### **Passo 2: Extração do Modelo**
```python
model = model_data['model']
features = model_data['features']
```
- Recupera modelo treinado e lista de features

### **Passo 3: Engenharia de Features**
```python
mes_num = mes.month
ano = mes.year
trimestre = (mes_num - 1) // 3 + 1

feature_values = {
    'mes_num': mes_num,
    'ano': ano,
    'temperatura': temp,
    'moradores': moradores,
    'trimestre': trimestre
}
```
- **Transforma:** Data em features numéricas
- **Calcula:** Trimestre automaticamente
- **Mantém:** Consistência com dados de treino

### **Passo 4: Preparação dos Dados**
```python
X_new = pd.DataFrame([[feature_values[feat] for feat in features]], columns=features)
```
- **Cria:** DataFrame com mesma estrutura do treino
- **Garante:** Ordem correta das features
- **Formato:** Uma linha com os valores de entrada

### **Passo 5: Predição**
```python
return model.predict(X_new)[0]
```
- **Executa:** Predição usando modelo treinado
- **Retorna:** Valor único (consumo previsto em kWh)

## Fluxo Completo

1. **Preparação:** Features + Target
2. **Divisão:** Treino/Teste (80/20)
3. **Treinamento:** Algoritmo escolhido
4. **Avaliação:** Múltiplas métricas
5. **Persistência:** Salvar modelo
6. **Predição:** Novos dados

## Considerações Importantes

- **Reprodutibilidade:** `random_state=42` em todos os modelos
- **Flexibilidade:** Adapta-se a features disponíveis
- **Robustez:** Tratamento de erros na carga de modelos
- **Eficiência:** Reutilização de modelos treinados
- **Interpretabilidade:** Importância das features para todos os algoritmos