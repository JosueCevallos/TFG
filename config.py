"""Configuración global: hiperparámetros y constantes compartidas por todos los modelos."""

FIGURAS_DIR = "figuras_memoria"

# Hiperparámetros de entrenamiento comunes
EPOCHS = 20
BATCH_SIZE = 84
LATENT_DIM = 16

# Hiperparámetros de diseño comunes a la CNN binaria y a la CNN de regresión
# Parametros escogidos segun el articulo, modificar para experimentos con la arquitectura de la red
CNN_BATCH_SIZE = 64
CNN_NUM_CONV_LAYERS = 6
CNN_NUM_FILTERS = 45
CNN_KERNEL_SIZE = 12
CNN_DENSE_INITIAL_UNITS = 188
CNN_NUM_DENSE_LAYERS = 3
CNN_DROPOUT_RATE = 0.18
CNN_LEARNING_RATE = 5.2e-4
#CNN Hiperparámetros

PERCENTILE_THRESHOLD = 90
PERCENTILE_THRESHOLD_GMM = 12
PERCENTILE_THRESHOLD_IF = 5
PERCENTILE_THRESHOLD_REG = 90  # igual criterio que el autoencoder: error alto = anomalía

# HIPERPARAMETROS ISOLATION FOREST
N_ESTIMATORS = 100
RANDOM_STATE = 42
PERCENTIL_UMBRAL = 5  # Percentil bajo de puntuación de normalidad para detectar anomalías
CONTAMINATION = 0.05  # Proporción de anomalías esperadas en los datos
