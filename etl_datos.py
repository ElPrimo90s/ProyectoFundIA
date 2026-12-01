"""
Fase 1: Extracción, Limpieza y Transformación de Datos (ETL)
Proyecto: Sistema con Inteligencia Artificial para la Redistribución Eficiente de Alimentos
Ubicación: Villahermosa, Tabasco
"""
import os
import json
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_PATH = os.path.join(DATA_DIR, "registros_crudos.csv")
CLEAN_PATH = os.path.join(DATA_DIR, "dataset_limpio.csv")
SUMMARY_PATH = os.path.join(DATA_DIR, "etl_resumen.json")


def generar_datos_crudos(n_registros: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Genera registros tabulares históricos simulados de comercios en Villahermosa, Tabasco."""
    np.random.seed(seed)

    comercios = [
        "Panadería La Tabasqueña",
        "Restaurante El Edén",
        "Supermercado Centro",
        "Fonda Tamulté",
    ]
    tipos_alimento = [
        "Panadería y Repostería",
        "Comida Preparada",
        "Frutas y Verduras",
        "Lácteos y Embutidos",
    ]
    climas = ["Soleado", "Nublado", "Lluvia Fuerte"]

    filas = []
    for _ in range(n_registros):
        comercio = np.random.choice(comercios)
        alimento = np.random.choice(tipos_alimento)
        dia_semana = int(np.random.randint(0, 7))  # 0=Lunes ... 6=Domingo
        clima = np.random.choice(climas, p=[0.45, 0.30, 0.25])
        es_festivo = int(np.random.choice([0, 1], p=[0.85, 0.15]))
        inventario_inicial_kg = float(np.round(np.random.uniform(25, 130), 1))

        # Avance de ventas al corte de mediodía
        avance_mediodia = np.random.uniform(0.35, 0.65)
        if clima == "Lluvia Fuerte" and alimento != "Panadería y Repostería":
            avance_mediodia -= 0.12
        elif clima == "Lluvia Fuerte" and alimento == "Panadería y Repostería":
            avance_mediodia += 0.08
        if dia_semana >= 4:
            avance_mediodia += 0.07

        avance_mediodia = float(np.clip(avance_mediodia, 0.15, 0.80))
        ventas_mediodia_kg = float(np.round(inventario_inicial_kg * avance_mediodia, 1))
        flujo_clientes = int(np.clip(ventas_mediodia_kg * np.random.uniform(2.0, 2.8), 10, 300))

        # Dinámica no lineal de ventas vespertinas y excedente al cierre
        ratio_tarde = 0.32
        if clima == "Lluvia Fuerte" and alimento == "Comida Preparada":
            ratio_tarde -= 0.18
        elif clima == "Lluvia Fuerte" and alimento == "Panadería y Repostería":
            ratio_tarde += 0.14
        elif clima == "Lluvia Fuerte":
            ratio_tarde -= 0.10

        if es_festivo == 1 and dia_semana < 5:
            ratio_tarde -= 0.14
        if dia_semana in [4, 5] and clima != "Lluvia Fuerte":
            ratio_tarde += 0.10
        if inventario_inicial_kg > 95 and avance_mediodia < 0.45:
            ratio_tarde -= 0.08

        ventas_totales = inventario_inicial_kg * np.clip(avance_mediodia + ratio_tarde, 0.20, 0.98)
        excedente_kg = float(np.round(max(0.0, inventario_inicial_kg - ventas_totales + np.random.normal(0, 1.4)), 2))

        filas.append({
            "comercio": comercio,
            "tipo_alimento": alimento,
            "dia_semana": dia_semana,
            "clima": clima,
            "es_festivo": es_festivo,
            "flujo_clientes_mediodia": flujo_clientes,
            "inventario_inicial_kg": inventario_inicial_kg,
            "ventas_mediodia_kg": ventas_mediodia_kg,
            "excedente_kg": excedente_kg,
        })

    df_crudo = pd.DataFrame(filas)

    # Inyectar ruido realista (valores nulos, negativos y atípicos) para demostrar el ETL
    df_crudo.loc[np.random.choice(n_registros, 30, replace=False), "inventario_inicial_kg"] = np.nan
    df_crudo.loc[np.random.choice(n_registros, 15, replace=False), "excedente_kg"] = 450.0
    df_crudo.loc[np.random.choice(n_registros, 10, replace=False), "ventas_mediodia_kg"] = -8.0

    return df_crudo


def ejecutar_etl() -> dict:
    """Ejecuta el flujo completo de extracción, limpieza y guardado del dataset."""
    os.makedirs(DATA_DIR, exist_ok=True)
    df_crudo = generar_datos_crudos()
    df_crudo.to_csv(RAW_PATH, index=False, encoding="utf-8")

    registros_iniciales = len(df_crudo)
    nulos_eliminados = int(df_crudo.isna().any(axis=1).sum())

    # 1. Eliminar registros con valores nulos
    df = df_crudo.dropna().copy()

    # 2. Filtrar inconsistencias de dominio (ventas negativas o inventario inválido)
    condicion_valida = (
        (df["ventas_mediodia_kg"] >= 0)
        & (df["inventario_inicial_kg"] > 0)
        & (df["ventas_mediodia_kg"] <= df["inventario_inicial_kg"])
    )
    inconsistentes_eliminados = int((~condicion_valida).sum())
    df = df[condicion_valida].copy()

    # 3. Filtrar valores atípicos extremos (percentil 98)
    q98 = float(df["excedente_kg"].quantile(0.98))
    condicion_outliers = (df["excedente_kg"] >= 0) & (df["excedente_kg"] <= q98)
    outliers_eliminados = int((~condicion_outliers).sum())
    df = df[condicion_outliers].copy()

    df.to_csv(CLEAN_PATH, index=False, encoding="utf-8")

    resumen = {
        "registros_crudos": registros_iniciales,
        "registros_limpios": len(df),
        "nulos_eliminados": nulos_eliminados,
        "inconsistentes_eliminados": inconsistentes_eliminados,
        "outliers_eliminados": outliers_eliminados,
        "umbral_outlier_kg": round(q98, 2),
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print("[ETL] Proceso completado exitosamente:")
    print(f"      - Registros crudos:   {resumen['registros_crudos']}")
    print(f"      - Registros limpios:  {resumen['registros_limpios']}")
    print(f"      - Descartados total:  {resumen['registros_crudos'] - resumen['registros_limpios']}")
    return resumen


if __name__ == "__main__":
    ejecutar_etl()
