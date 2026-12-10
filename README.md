# TFG — Discriminación de ruido en señales temporales
UAH — Ingeniería de Computadores

## Introducción
Este Trabajo de Fin de Grado compara distintos modelos de aprendizaje automático para distinguir, en las trazas temporales de un sensor TES (Transition Edge Sensor), los pulsos de señal real ("Light") de los pulsos de ruido o fondo ("Dark"). El objetivo es evaluar qué enfoques discriminan mejor entre ambas clases y en qué condiciones, principalmente bajo un paradigma no supervisado o semi-supervisado (detección de anomalías), y comparar sus resultados frente a una CNN supervisada de referencia.

## Herramientas software
- Python 3.11 (entorno conda `tfg`).
- `scikit-learn` (GMM, Isolation Forest, métricas y preprocesado), `tensorflow`/`keras` (CNNs y autoencoders), `numpy`/`scipy` (cálculo numérico y estadístico), `matplotlib`/`seaborn` (visualización).
- `uproot` para leer los ficheros de datos en formato ROOT.
- LaTeX para redactar la memoria. 

## Datos de partida
Los datos provienen de dos ficheros ROOT capturados con un sistema de adquisición Alazar: uno de pulsos **Light** (generados por calibración láser) y otro de pulsos **Dark** (fondo/ruido, sin disparo láser). Cada traza registra el voltaje de salida del TES en función del tiempo; de cada pulso se recorta una ventana de muestras alrededor del evento para el entrenamiento y la evaluación de los modelos. El conjunto Light cuenta con varios miles de pulsos y el conjunto Dark, cerca del doble.

## Modelos utilizados
Se implementan y comparan cinco enfoques, todos evaluados mediante curvas ROC/AUC sobre un conjunto de test común:
- **CNN de clasificación binaria** — referencia supervisada (Light/Dark).
- **Autoencoders** (variantes Solo Light, Solo Dark y Light+Dark) — anomalía vía error de reconstrucción.
- **GMM** (mezcla de gaussianas) sobre características extraídas del pulso (amplitud, tiempos de subida/bajada) — anomalía vía log-verosimilitud.
- **Isolation Forest** sobre la traza completa — anomalía vía longitud media de aislamiento.
- **CNN de regresión** (predicción de la amplitud mínima del pulso) — anomalía vía error de predicción.

## Conclusiones
El pipeline completo (carga de datos, entrenamiento, evaluación y comparación de los 5 modelos) está implementado, verificado y modularizado en varios ficheros Python independientes. Un hallazgo transversal a varios modelos es que una parte de los pulsos Dark resulta físicamente muy similar a los Light (fotones de fondo cercanos a la longitud de onda del láser de calibración), lo que limita una discriminación perfecta y debe tenerse en cuenta al interpretar los resultados. La redacción final de resultados y conclusiones detalladas se recoge en la memoria del TFG.
