# Desarrollo de un Sistema con Inteligencia Artificial para la Redistribución Eficiente de Alimentos

**Universidad Tecnológica de Tabasco (UTTAB)**  
**Materia:** Fundamentos de Inteligencia Artificial  
**Docente:** Dr. Alfredo de Jesús Gutiérrez Gómez  

## Integrantes
* Christopher Martínez Alejo
* Brayton Jared Zetina Juárez
* Jorge Eduardo Cahero Hernández
* Pablo López Chablé

## Descripción
Sistema predictivo basado en Aprendizaje Automático (*Machine Learning*) diseñado para estimar excedentes alimentarios diarios en comercios de Villahermosa, Tabasco, utilizando únicamente registros tabulares históricos (ventas, inventario, clima, día de la semana y festividades). Cuando la predicción supera el umbral crítico (8 kg), el motor de inferencia dispara automáticamente una alerta push dirigida al Banco de Alimentos local para coordinar el acopio anticipado.

> **Alcance delimitado:** Este prototipo trabaja estrictamente con datos tabulares y alertas móviles; no requiere hardware IoT, cámaras de visión por computadora, pasarelas de pago ni rastreo GPS de flotillas.

## Arquitectura del Proyecto
1. `etl_datos.py` — Extracción, limpieza y preprocesamiento (ETL) de registros históricos locales.
2. `entrenar_modelo.py` — División 80/20, entrenamiento y comparación entre Regresión Lineal y Random Forest Regressor mediante RMSE y $R^2$.
3. `app.py` — Backend en Flask con API REST, motor de inferencia y almacenamiento de alertas en SQLite.
4. `templates/index.html` — Interfaz orientada a dispositivos móviles con visualización de predicciones, panel de alertas push para rescatistas y tablero de métricas del modelo.

## Instalación y Ejecución
```bash
# 1. Clonar repositorio
git clone https://github.com/ElPrimo90s/ProyectoFundIA.git
cd ProyectoFundIA

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar el flujo ETL (Fase 1)
python etl_datos.py

# 4. Entrenar y evaluar el modelo de IA (Fase 2)
python entrenar_modelo.py

# 5. Iniciar la aplicación web/móvil (Fases 3 y 4)
python app.py
```
Abrir en el navegador: `http://127.0.0.1:5000`
