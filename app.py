"""
Fase 3 y 4: Backend API, Motor de Inferencia en Tiempo Real y Módulo de Alertas Push
Proyecto: Desarrollo de un Sistema con Inteligencia Artificial para la Redistribución Eficiente de Alimentos
"""
import os
import json
import sqlite3
from datetime import datetime
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from entrenar_modelo import (
    COLUMNS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    entrenar_y_evaluar,
)

BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, "data", "alertas.db")
UMBRAL_ALERTA_KG = 8.0

DIRECCIONES_VILLAHERMOSA = {
    "Panadería La Tabasqueña": "Av. Paseo Tabasco 412, Col. Jesús García, Villahermosa",
    "Restaurante El Edén": "Av. Adolfo Ruiz Cortines 820, Col. Atasta, Villahermosa",
    "Supermercado Centro": "Calle Juárez 215, Zona Luz, Centro, Villahermosa",
    "Fonda Tamulté": "Av. Gregorio Méndez Magaña 1504, Col. Tamulté, Villahermosa",
}

app = Flask(__name__)

# Garantizar que el modelo esté entrenado antes de iniciar el servidor
if not os.path.exists(MODEL_PATH) or not os.path.exists(COLUMNS_PATH):
    entrenar_y_evaluar()

modelo_ia = joblib.load(MODEL_PATH)
with open(COLUMNS_PATH, "r", encoding="utf-8") as f:
    columnas_modelo = json.load(f)


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alertas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha_hora TEXT NOT NULL,
                comercio TEXT NOT NULL,
                direccion TEXT NOT NULL,
                tipo_alimento TEXT NOT NULL,
                excedente_predicho_kg REAL NOT NULL,
                nivel_riesgo TEXT NOT NULL,
                clima TEXT NOT NULL,
                estado TEXT NOT NULL DEFAULT 'Pendiente de acopio'
            )
            """
        )
        conn.commit()


init_db()


@app.route("/")
def index():
    return render_template("index.html", umbral=UMBRAL_ALERTA_KG)


@app.route("/api/metricas", methods=["GET"])
def obtener_metricas():
    if not os.path.exists(METRICS_PATH):
        entrenar_y_evaluar()
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metricas = json.load(f)
    metricas["umbral_alerta_kg"] = UMBRAL_ALERTA_KG
    return jsonify(metricas)


@app.route("/api/predecir", methods=["POST"])
def predecir_excedente():
    datos = request.get_json(force=True)

    comercio = datos.get("comercio", "Panadería La Tabasqueña")
    tipo_alimento = datos.get("tipo_alimento", "Panadería y Repostería")
    dia_semana = int(datos.get("dia_semana", 2))
    clima = datos.get("clima", "Soleado")
    es_festivo = int(datos.get("es_festivo", 0))
    flujo_clientes = int(datos.get("flujo_clientes_mediodia", 80))
    inventario_inicial = float(datos.get("inventario_inicial_kg", 80.0))
    ventas_mediodia = float(datos.get("ventas_mediodia_kg", 35.0))

    if inventario_inicial <= 0 or ventas_mediodia < 0 or ventas_mediodia > inventario_inicial:
        return jsonify({"error": "Las ventas de mediodía no pueden ser negativas ni superar el inventario inicial."}), 400

    entrada_df = pd.DataFrame(
        [
            {
                "tipo_alimento": tipo_alimento,
                "dia_semana": dia_semana,
                "clima": clima,
                "es_festivo": es_festivo,
                "flujo_clientes_mediodia": flujo_clientes,
                "inventario_inicial_kg": inventario_inicial,
                "ventas_mediodia_kg": ventas_mediodia,
            }
        ]
    )

    entrada_encoded = pd.get_dummies(
        entrada_df,
        columns=["tipo_alimento", "clima"],
        drop_first=False,
        dtype=float,
    )
    # Alinear columnas exactamente con las usadas en el entrenamiento
    entrada_alineada = entrada_encoded.reindex(columns=columnas_modelo, fill_value=0.0)

    prediccion = float(modelo_ia.predict(entrada_alineada)[0])
    excedente_kg = round(max(0.0, min(prediccion, inventario_inicial - ventas_mediodia)), 2)

    if excedente_kg >= 18.0:
        nivel_riesgo = "Crítico"
    elif excedente_kg >= UMBRAL_ALERTA_KG:
        nivel_riesgo = "Alto"
    elif excedente_kg >= 4.0:
        nivel_riesgo = "Moderado"
    else:
        nivel_riesgo = "Bajo"

    alerta_generada = None
    if excedente_kg >= UMBRAL_ALERTA_KG:
        fecha_hora = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        direccion = DIRECCIONES_VILLAHERMOSA.get(comercio, "Villahermosa, Tabasco")
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.execute(
                """
                INSERT INTO alertas (
                    fecha_hora, comercio, direccion, tipo_alimento,
                    excedente_predicho_kg, nivel_riesgo, clima, estado
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Pendiente de acopio')
                """,
                (fecha_hora, comercio, direccion, tipo_alimento, excedente_kg, nivel_riesgo, clima),
            )
            alerta_id = cursor.lastrowid
            conn.commit()

        alerta_generada = {
            "id": alerta_id,
            "fecha_hora": fecha_hora,
            "comercio": comercio,
            "direccion": direccion,
            "tipo_alimento": tipo_alimento,
            "excedente_predicho_kg": excedente_kg,
            "nivel_riesgo": nivel_riesgo,
            "clima": clima,
            "estado": "Pendiente de acopio",
            "mensaje_push": (
                f"Alerta de Rescate: {comercio} proyecta {excedente_kg} kg de "
                f"{tipo_alimento} antes del cierre. Coordinar acopio."
            ),
        }

    # Estimación de impacto ambiental evitado (~2.5 kg CO2e por kg de alimento rescatado, ref. FAO)
    co2_evitado_kg = round(excedente_kg * 2.5, 1)

    return jsonify(
        {
            "excedente_predicho_kg": excedente_kg,
            "nivel_riesgo": nivel_riesgo,
            "umbral_alerta_kg": UMBRAL_ALERTA_KG,
            "alerta_disparada": alerta_generada is not None,
            "alerta": alerta_generada,
            "co2_potencial_evitado_kg": co2_evitado_kg,
        }
    )


@app.route("/api/alertas", methods=["GET"])
def listar_alertas():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        filas = conn.execute("SELECT * FROM alertas ORDER BY id DESC LIMIT 30").fetchall()
    return jsonify([dict(fila) for fila in filas])


@app.route("/api/alertas/<int:alerta_id>/confirmar", methods=["POST"])
def confirmar_recoleccion(alerta_id: int):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE alertas SET estado = 'Recolección confirmada' WHERE id = ?",
            (alerta_id,),
        )
        conn.commit()
    return jsonify({"id": alerta_id, "estado": "Recolección confirmada"})


if __name__ == "__main__":
    print("Iniciando servidor en http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)
