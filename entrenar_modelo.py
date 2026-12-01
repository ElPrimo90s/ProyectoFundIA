"""
Fase 2: Selección, Entrenamiento y Validación del Modelo Predictivo (Machine Learning)
División 80/20, comparación entre Regresión Lineal y Random Forest usando RMSE y R².
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

from etl_datos import CLEAN_PATH, SUMMARY_PATH, ejecutar_etl

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODELS_DIR, "modelo_excedentes.pkl")
COLUMNS_PATH = os.path.join(MODELS_DIR, "columnas_modelo.json")
METRICS_PATH = os.path.join(MODELS_DIR, "metricas.json")

FEATURES_BASE = [
    "tipo_alimento",
    "dia_semana",
    "clima",
    "es_festivo",
    "flujo_clientes_mediodia",
    "inventario_inicial_kg",
    "ventas_mediodia_kg",
]


def entrenar_y_evaluar() -> dict:
    """Entrena modelos supervisados, evalúa RMSE y guarda el mejor modelo."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    if not os.path.exists(CLEAN_PATH):
        ejecutar_etl()

    df = pd.read_csv(CLEAN_PATH)

    X = pd.get_dummies(
        df[FEATURES_BASE],
        columns=["tipo_alimento", "clima"],
        drop_first=False,
        dtype=float,
    )
    y = df["excedente_kg"]

    # División 80% entrenamiento / 20% validación
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Modelo 1: Regresión Lineal Múltiple
    modelo_lr = LinearRegression()
    modelo_lr.fit(X_train, y_train)
    pred_lr = modelo_lr.predict(X_test)
    rmse_lr = float(np.sqrt(mean_squared_error(y_test, pred_lr)))
    r2_lr = float(r2_score(y_test, pred_lr))

    # Modelo 2: Random Forest Regressor
    modelo_rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
    )
    modelo_rf.fit(X_train, y_train)
    pred_rf = modelo_rf.predict(X_test)
    rmse_rf = float(np.sqrt(mean_squared_error(y_test, pred_rf)))
    r2_rf = float(r2_score(y_test, pred_rf))

    # Seleccionar el modelo con menor RMSE
    if rmse_rf <= rmse_lr:
        mejor_modelo = modelo_rf
        nombre_ganador = "Random Forest Regressor"
        importancias = [
            {"variable": col, "importancia": round(float(imp) * 100, 2)}
            for col, imp in sorted(
                zip(X.columns, modelo_rf.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )[:6]
        ]
    else:
        mejor_modelo = modelo_lr
        nombre_ganador = "Regresión Lineal Múltiple"
        importancias = []

    joblib.dump(mejor_modelo, MODEL_PATH)

    with open(COLUMNS_PATH, "w", encoding="utf-8") as f:
        json.dump(list(X.columns), f, indent=2, ensure_ascii=False)

    etl_resumen = {}
    if os.path.exists(SUMMARY_PATH):
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            etl_resumen = json.load(f)

    metricas = {
        "modelo_seleccionado": nombre_ganador,
        "division_datos": "80% Entrenamiento / 20% Validación",
        "total_entrenamiento": len(X_train),
        "total_validacion": len(X_test),
        "comparativa": {
            "regresion_lineal": {"rmse_kg": round(rmse_lr, 3), "r2": round(r2_lr, 4)},
            "random_forest": {"rmse_kg": round(rmse_rf, 3), "r2": round(r2_rf, 4)},
        },
        "importancia_variables": importancias,
        "etl": etl_resumen,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    print("[ML] Entrenamiento finalizado:")
    print(f"     - Regresión Lineal -> RMSE: {rmse_lr:.3f} kg | R²: {r2_lr:.4f}")
    print(f"     - Random Forest    -> RMSE: {rmse_rf:.3f} kg | R²: {r2_rf:.4f}")
    print(f"     - Modelo ganador guardado: {nombre_ganador}")
    return metricas


if __name__ == "__main__":
    entrenar_y_evaluar()
