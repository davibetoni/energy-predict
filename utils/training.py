import pickle
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import numpy as np
import os

MODEL_PATH = "models/model.pkl"

def train_model(df, model_type="RandomForest"):
    # Features para treino
    feature_cols = ["mes_num", "ano", "temperatura", "moradores", "trimestre"]
    available_features = [col for col in feature_cols if col in df.columns]
    
    X = df[available_features]
    y = df["consumo_kwh"]
    
    # Split treino/teste
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Selecionar modelo
    if model_type == "LinearRegression":
        model = LinearRegression()
    elif model_type == "LightGBM":
        model = lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
    else:  # RandomForest
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    
    # Treinar
    model.fit(X_train, y_train)
    
    # Predições
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)
    
    # Métricas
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
        },
        "predictions": {
            "train": train_preds.tolist(),
            "test": test_preds.tolist(),
            "y_train": y_train.tolist(),
            "y_test": y_test.tolist()
        },
        "features": available_features,
        "model_type": model_type
    }
    
    # Importância das features
    if hasattr(model, 'feature_importances_'):
        metrics["feature_importance"] = dict(zip(available_features, model.feature_importances_))
    elif hasattr(model, 'coef_'):
        metrics["feature_importance"] = dict(zip(available_features, abs(model.coef_)))
    
    # Salvar modelo
    model_data = {
        'model': model,
        'features': available_features,
        'model_type': model_type
    }
    
    # Criar diretório se não existir
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)
    
    return model, metrics

def load_model():
    try:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except:
        return None

def predict(model_data, mes, temp, moradores):
    if not model_data:
        return None
    
    model = model_data['model']
    features = model_data['features']
    
    # Criar features para predição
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
    
    # Usar apenas features disponíveis
    X_new = pd.DataFrame([[feature_values[feat] for feat in features]], columns=features)
    
    return model.predict(X_new)[0]