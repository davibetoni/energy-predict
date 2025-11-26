# 🔌 Sistema Inteligente de Previsão de Consumo de Energia

Sistema completo de análise e previsão de consumo de energia residencial usando Machine Learning e Streamlit.

## 🚀 Funcionalidades

### 📊 Análise Exploratória
- Upload de dados (CSV/XLSX) ou uso de dados sintéticos
- Visualizações interativas (séries temporais, distribuições, correlações)
- Análise de sazonalidade
- Estatísticas descritivas completas

### 🤖 Treinamento de Modelos
- **3 algoritmos disponíveis:**
  - Random Forest (padrão)
  - Linear Regression
  - LightGBM
- Métricas de avaliação (MAE, RMSE, R²)
- Gráficos Real vs Predito
- Importância das variáveis

### 🔮 Previsões
- Previsão individual por mês
- Previsões em lote (12 meses futuros)
- Comparação com histórico
- Classificação de consumo (Alto/Normal/Baixo)

## 📁 Estrutura do Projeto

```
trabalho_final/
├── app.py                 # Aplicação principal Streamlit
├── requirements.txt       # Dependências
├── README.md             # Documentação principal
├── TRAINING_GUIDE.md     # Guia detalhado do módulo training.py
├── .gitignore           # Arquivos ignorados
└── utils/
    ├── preprocessing.py  # Processamento de dados
    └── training.py      # Treinamento de modelos
```

## 🛠️ Instalação e Execução

### 1. Clone o repositório
```bash
git clone <seu-repositorio>
cd trabalho_final
```

### 2. Instale as dependências
```bash
pip install -r requirements.txt
```

### 3. Execute a aplicação
```bash
streamlit run app.py
```

### 4. Acesse no navegador
```
http://localhost:8501
```

## 📊 Formato dos Dados

O sistema detecta automaticamente as colunas, mas recomenda-se:

```csv
mes,consumo_kwh,temperatura,moradores
2020-01-01,250.5,28.5,3
2020-02-01,280.2,30.1,3
2020-03-01,220.8,25.4,3
```

**Colunas aceitas:**
- **Data:** mes, data, date
- **Consumo:** consumo, kwh
- **Temperatura:** temp, temperatura
- **Moradores:** morador, moradores, pessoa

## 🚀 Deploy no Streamlit Cloud

### 1. Prepare o repositório
- Certifique-se que todos os arquivos estão commitados
- Verifique se `requirements.txt` está atualizado

### 2. Deploy
1. Acesse [share.streamlit.io](https://share.streamlit.io)
2. Conecte sua conta GitHub
3. Selecione o repositório
4. Configure:
   - **Main file path:** `app.py`
   - **Python version:** 3.9+

### 3. Configurações adicionais
O sistema funciona 100% na nuvem, sem necessidade de configurações extras.

## 🔧 Tecnologias Utilizadas

- **Frontend:** Streamlit
- **ML:** scikit-learn, LightGBM
- **Visualização:** Plotly, Matplotlib, Seaborn
- **Dados:** Pandas, NumPy
- **Deploy:** Streamlit Cloud

## 📈 Exemplos de Uso

### 1. Dados de Exemplo
O sistema inclui dados sintéticos para demonstração com:
- 48 meses de histórico (2020-2023)
- Sazonalidade realística
- Correlação temperatura-consumo

### 2. Upload de Dados
Aceita arquivos CSV/XLSX com detecção automática de colunas.

### 3. Modelos Disponíveis
- **Random Forest:** Melhor para dados não-lineares
- **Linear Regression:** Rápido e interpretável
- **LightGBM:** Alta performance para grandes datasets

## 🎯 Métricas de Avaliação

- **MAE (Mean Absolute Error):** Erro médio absoluto
- **RMSE (Root Mean Square Error):** Raiz do erro quadrático médio
- **R² (Coefficient of Determination):** Coeficiente de determinação

## 🔮 Funcionalidades de Previsão

### Previsão Individual
- Selecione mês, temperatura e número de moradores
- Resultado instantâneo com contexto

### Previsões Futuras
- 12 meses de previsões automáticas
- Gráfico histórico vs futuro
- Tabela detalhada

## 📚 Documentação Técnica

- **[TRAINING_GUIDE.md](TRAINING_GUIDE.md):** Explicação detalhada do funcionamento do módulo training.py
  - Pipeline completo de ML
  - Funcionamento de cada algoritmo
  - Métricas de avaliação
  - Sistema de predições

## 📞 Suporte

Para dúvidas ou problemas:
1. Verifique se todas as dependências estão instaladas
2. Confirme o formato dos dados
3. Teste com os dados de exemplo primeiro
4. Consulte o [TRAINING_GUIDE.md](TRAINING_GUIDE.md) para detalhes técnicos

## 📄 Licença

Projeto acadêmico - UNESP - Inteligência Artificial