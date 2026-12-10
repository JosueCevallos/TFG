import os
import uproot
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras.layers as layers
import keras.models as models
import keras.initializers as initializers
from keras import Input
from sklearn.model_selection import train_test_split
import matplotlib.ticker as ticker
from keras.layers import Conv1D
from keras.models import Model
import matplotlib.ticker as ticker
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix, accuracy_score
from sklearn.decomposition import PCA
import seaborn as sns

from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

from sklearn.ensemble import IsolationForest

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

PERCENTILE_THRESHOLD = 95
PERCENTILE_THRESHOLD_GMM = 7
PERCENTILE_THRESHOLD_IF = 5

# HIPERPARAMETROS ISOLATION FOREST
N_ESTIMATORS = 100
RANDOM_STATE = 42
PERCENTIL_UMBRAL = 5  # Percentil bajo de puntuación de normalidad para detectar anomalías
CONTAMINATION = 0.05  # Proporción de anomalías esperadas en los datos

def guardar_figura(nombre):
    """Guardar la figura actual"""
    os.makedirs(FIGURAS_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIGURAS_DIR, f"{nombre}.png"), dpi=150, bbox_inches="tight")

""" BLOQUE MENU PRINCIPAL """

def mostrar_menu():
    """Muestra el menú principal."""

    print("\n" + "=" * 50)
    print("      TFG - DISCRIMINACIÓN DE RUIDO")
    print("=" * 50)
    print("1. Mostrar jerarquía datasets")
    print("2. Cargar datasets")
    print("3. Estudio de datasets")
    print("4. Selección de ventana de muestras")
    print("5. CNN de clasificación binaria (entrenar y evaluar)")
    print("6. Autoencoders (entrenar y evaluar)")
    print("7. Gaussian Mixture Model - GMM (entrenar y evaluar)")
    print("8. Isolation Forest")
    print("9. Modelo CNN de regresión")
    print("10. Comparación de modelos")
    print("0. Salir")
    print("=" * 50)

def main():

    # Variables de estado
    light_dataset_raw = None
    dark_dataset_raw  = None
    LIGHT_PULSES = None
    DARK_PULSES  = None
    X_light = X_dark = X_light_test = X_dark_test = None
    model = history = X_test_cnn = y_test_cnn = None
    y_proba = y_pred = roc_auc_cnn = fpr_cnn = tpr_cnn = None
    resultados_autoencoders = None
    errores_autoencoders    = None
    gmm = None
    resultados_gmm = None
    resultados_if = None
    resultados_reg = None
    err_reg_light = err_reg_dark = roc_auc_reg = fpr_reg = tpr_reg = None

    while True:

        mostrar_menu()
        opcion = input("Seleccione una opción: ")
        # --------------------------------------------------
        # 0. Salir
        # --------------------------------------------------
        if opcion == "0":
            print("\nFinalizando programa...")
            break
        # --------------------------------------------------
        # Comprobación de pasos previos
        # --------------------------------------------------
        if not comprobar_pasos_previos(opcion, locals()):
            continue

        # --------------------------------------------------
        # 1. Mostrar jerarquía datasets
        # --------------------------------------------------
        elif opcion == "1":
            light_dataset_raw = mostrar_estructura_dataset("TES1-0.3RN-5GHz-50MHz-laser-5s-trigger-10mV.root")
            dark_dataset_raw = mostrar_estructura_dataset("TES1-0.3RN-5GHz-50MHz-extrinsic-2d-trigger-10mV.root")
        # --------------------------------------------------
        # 2. Cargar datasets
        # --------------------------------------------------
        elif opcion == "2":
            LIGHT_PULSES, DARK_PULSES = cargar_datasets(light_dataset_raw, dark_dataset_raw)
        # --------------------------------------------------
        # 3. Estudio datasets
        # --------------------------------------------------
        elif opcion == "3":
            n = int(input("Número de trazas a visualizar: "))
            LIGHT_PULSES_SIN_OFFSET, DARK_PULSES_SIN_OFFSET = estudio_datasets(LIGHT_PULSES,DARK_PULSES,n,1200,2600)
        # --------------------------------------------------
        # 4. Selección ventana
        # --------------------------------------------------
        elif opcion == "4":
            n_samples = int(input("Número de muestras por clase para entrenamiento: "))
            inicio = int(input("Inicio ventana de muestras: "))
            fin = int(input("Fin ventana de muestras: "))
            X_light, X_dark, X_light_test, X_dark_test = seleccionar_ventana_muestras(LIGHT_PULSES_SIN_OFFSET, DARK_PULSES_SIN_OFFSET,n_samples, inicio, fin)
        # --------------------------------------------------
        # 5. CNN de clasificación binaria
        # --------------------------------------------------
        elif opcion == "5":

            print("\n[Módulo CNN Binaria]")
            model, history, X_test_cnn, y_test_cnn = entrenar_modelo_cnn(X_light, X_dark, X_light_test, X_dark_test)
            y_proba, y_pred, roc_auc_cnn, fpr_cnn, tpr_cnn = evaluar_cnn(model, history, X_test_cnn, y_test_cnn)
            print("\n Fin CNN Binaria ")
        # --------------------------------------------------
        # 6. AUTOENCODERS
        # --------------------------------------------------
        elif opcion == "6":
            print("\n[Módulo Autoencoders]")
            resultados_autoencoders = entrenar_autoencoders(X_light, X_dark, X_light_test, X_dark_test)
            print("Entrenamiento completado.")
            errores_autoencoders = evaluar_autoencoders(resultados_autoencoders)
            print("Fin de la evaluación.")

        # --------------------------------------------------
        # 7. GMM
        # --------------------------------------------------
        elif opcion == "7":
            print("\n[Módulo GMM]")
            resultados_gmm =  entrenar_gmm(X_light, X_dark, X_light_test, X_dark_test)
            print("Entrenamiento modelo GMM Completado.")
            print("Evaluación modelo GMM.")
            resultados_gmm = evaluar_gmm(resultados_gmm)
        # --------------------------------------------------
        # 8. Isolation Forest
        # --------------------------------------------------
        elif opcion == "8":
            print("\n[Módulo Isolation Forest]")
            resultados_if_train = entrenar_isolation_forest(X_light)
            resultados_if = evaluar_isolation_forest(resultados_if_train, X_light_test, X_dark_test)

        # --------------------------------------------------
        # 9. MODELO CNN DE REGRESION
        # --------------------------------------------------
        elif opcion == "9":
            print("\n[Módulo CNN de regresión]")
            resultados_reg = entrenar_cnn_regresion(X_light, X_dark)
            err_reg_light, err_reg_dark, roc_auc_reg, fpr_reg, tpr_reg = evaluar_cnn_regresion(resultados_reg)
        # --------------------------------------------------
        # 10. Comparación
        # --------------------------------------------------
        elif opcion == "10":
            print("\nComparación de modelos.")
            comparar_modelos(roc_auc_cnn, fpr_cnn, tpr_cnn,
                             errores_autoencoders["roc_auc_ae"], errores_autoencoders["fpr_ae"], errores_autoencoders["tpr_ae"],
                             resultados_gmm["roc_auc_gmm"], resultados_gmm["fpr_gmm"], resultados_gmm["tpr_gmm"],
                             resultados_if["roc_auc_if"], resultados_if["fpr_if"], resultados_if["tpr_if"],
                             roc_auc_reg, fpr_reg, tpr_reg,
                             nombre_gmm=resultados_gmm["nombre_mejor_gmm"],
                             nombre_ae=errores_autoencoders["nombre_mejor_ae"])

        # --------------------------------------------------

        else:
            print("Opción no válida.")


# ================================================
# --------- BLOQUE FUNCIONES AUXILIARES ---------
# ===============================================
#validacion por si falta un paso previo
PASOS_PREVIOS = {
    "2":  ["light_dataset_raw", "dark_dataset_raw"],
    "3":  ["LIGHT_PULSES"],
    "4":  ["LIGHT_PULSES"],
    "5":  ["X_light"],
    "6":  ["X_light"],
    "7":  ["X_light"],
    "8":  ["X_light"],
    "9":  ["X_light"],
    "10": ["roc_auc_cnn", "errores_autoencoders", "resultados_gmm", "resultados_if", "roc_auc_reg"],
}


def comprobar_pasos_previos(opcion, variables_locales):
    """
    OBJ: Comprueba si las variables necesarias para ejecutar 'opcion'
         ya existen (no son None).
    PARAMS:
        opcion : (str) Opción del menú seleccionada.
        variables_locales : (dict) resultado de locals() en el punto de llamada.
    RETURNS:
        (bool) True si todas las dependencias están satisfechas, False si falta alguna.
    """
    for nombre_var in PASOS_PREVIOS.get(opcion, []):
        if variables_locales.get(nombre_var) is None:
            print("\nHay un paso previo pendiente de procesar.")
            return False
    return True

def mostrar_estructura_dataset(root_file):
    """
    Muestra la estructura interna de los
    datasets.
    """
    dataset_raw = uproot.open(root_file)
    trees = dataset_raw.keys()
    branches = []
    for tree in trees:
        branches.append(dataset_raw[tree].keys())

    print("root_file")
    for i in range(len(trees)):
        print(f"└── TTree: {trees[i]}")
        print(f"    └── branches: {branches[i]}")
    
    return dataset_raw

def cargar_datasets(light_dataset_raw, dark_dataset_raw):
    """
    OBJ: Cargar los datasets LIGHT y DARK desde los ficheros ROOT.
    PARAMS:
        light_dataset_raw : (uproot.Dataset) Dataset RAW de pulsos LIGHT.
        dark_dataset_raw : (uproot.Dataset) Dataset RAW de pulsos DARK.
    RETURNS:
        LIGHT_PULSES : (np.ndarray) Pulsos procedentes del dataset LIGHT.
        DARK_PULSES : (np.ndarray) Pulsos procedentes del dataset DARK.
    """

    # Apertura de árboles ROOT
    tree_light_data = light_dataset_raw["alazar_data"]
    tree_light_parameters = light_dataset_raw["alazar_parameters"]
    tree_dark_data = dark_dataset_raw["alazar_data"]
    tree_dark_parameters = dark_dataset_raw["alazar_parameters"]

    # Extracción de pulsos
    LIGHT_PULSES = tree_light_data["dataChA"].array(library="np")
    DARK_PULSES = tree_dark_data["dataChA"].array(library="np")

    # Información de carga
    print("\n======================================")
    print("      PREPARACIÓN DE DATOS")
    print("======================================")

    print("\nDataset LIGHT")
    print(f"\nNúmero de pulsos LIGHT: {LIGHT_PULSES.shape[0]}")
    print(f"Muestras por pulso: {LIGHT_PULSES[0].shape[0]}")

    print("\nDataset DARK")
    print(f"\nNúmero de pulsos DARK: {DARK_PULSES.shape[0]}")
    print(f"Muestras por pulso: {DARK_PULSES[0].shape[0]}")

    print("\nShapes completos:")
    print(f"LIGHT_PULSES.shape = {LIGHT_PULSES.shape}")
    print(f"DARK_PULSES.shape  = {DARK_PULSES.shape}")

    return LIGHT_PULSES, DARK_PULSES

def estudio_datasets(light_dataset, dark_dataset,n_trazas,ventana_ini,ventana_fin):
    """
    OBJ: estudio exploratorio de los datasets LIGHT y DARK.
    PARAMS:
        LIGHT_PULSES : (np.ndarray) Pulsos de luz.
        DARK_PULSES : (np.ndarray) Pulsos de fondo.
        n_trazas : (int) Número de trazas a visualizar.
        ventana_ini : (int) Inicio de la ventana de interés.
        ventana_fin : (int) Fin de la ventana de interés.
    """

    print("\n=====================================")
    print("        ESTUDIO DE DATASETS")
    print("======================================")

    print(f"\nNúmero de pulsos LIGHT: {len(light_dataset)}")
    print(f"Número de pulsos DARK : {len(dark_dataset)}")
    print(f"Muestras por traza    : {light_dataset[0].shape[0]}")

    trazas_light_sin_offset = []
    trazas_dark_sin_offset = []

    for traza in light_dataset:
        offset = np.mean(traza[:1200]) if ventana_ini > 0 else 0.0 #1200 es el limite antes de empezar un pulso
        trazas_light_sin_offset.append(traza - offset)
    for traza in dark_dataset:
        offset = np.mean(traza[:1200]) if ventana_ini > 0 else 0.0
        trazas_dark_sin_offset.append(traza - offset)

    # ===================================
    # Trazas LIGHT individuales en escala temporal (Con vs Sin Offset)
    # ===================================
    #TESTING
    """
    fig, axes = plt.subplots(n_trazas, 2, figsize=(18, 2 * n_trazas))
    if n_trazas == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n_trazas):
        t = np.arange(len(light_dataset[i])) / 50
        # Con offset
        axes[i, 0].plot(t, light_dataset[i] * 1000)
        axes[i, 0].set_ylabel("V (mV)")
        axes[i, 0].set_xlabel("t (µs)")
        axes[i, 0].set_title(f"Traza LIGHT {i} (Con offset)")
        axes[i, 0].yaxis.set_major_locator(ticker.MultipleLocator(5))

        # Sin offset
        axes[i, 1].plot(t, trazas_light_sin_offset[i] * 1000, color="orange")
        axes[i, 1].set_ylabel("V (mV)")
        axes[i, 1].set_xlabel("t (µs)")
        axes[i, 1].set_title(f"Traza LIGHT {i} (Sin offset)")
        axes[i, 1].yaxis.set_major_locator(ticker.MultipleLocator(5))
    plt.tight_layout()
    #guardar_figura("comparativa_trazas_temporales_light")
    plt.show()

    # ===================================
    # Primeras trazas LIGHT (Con vs Sin Offset)
    # ===================================

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

    # izquierda: Con offset
    for i in range(n_trazas):
        ax1.plot(light_dataset[i], alpha=0.7)
    ax1.set_title(f"Primeras {n_trazas} trazas LIGHT (Con offset)")
    ax1.set_xlabel("Muestras")
    ax1.set_ylabel("Vout (V)")
    ax1.grid(color='gray', linestyle='--', linewidth=0.2)
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.0025))
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(600))

    # derecha: Sin offset
    for i in range(n_trazas):
        ax2.plot(trazas_light_sin_offset[i], alpha=0.7)
    ax2.set_title(f"Primeras {n_trazas} trazas LIGHT (Sin offset)")
    ax2.set_xlabel("Muestras")
    ax2.set_ylabel("Vout (V)")
    ax2.grid(color='gray', linestyle='--', linewidth=0.2)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(0.0025))
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(600))

    plt.tight_layout()
    #guardar_figura("comparativa_primeras_trazas_light")
    plt.show()

    # ===================================
    # Primeras trazas DARK (Con vs Sin Offset)
    # ===================================

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

    # izquierda: Con offset
    for i in range(n_trazas):
        ax1.plot(dark_dataset[i], alpha=0.7)
    ax1.set_title(f"Primeras {n_trazas} trazas DARK (Con offset)")
    ax1.set_xlabel("Muestras")
    ax1.set_ylabel("Vout (V)")
    ax1.grid(color='gray', linestyle='--', linewidth=0.2)
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.0025))
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(600))

    # derecha: Sin offset
    for i in range(n_trazas):
        ax2.plot(trazas_dark_sin_offset[i], alpha=0.7)
    ax2.set_title(f"Primeras {n_trazas} trazas DARK (Sin offset)")
    ax2.set_xlabel("Muestras")
    ax2.set_ylabel("Vout (V)")
    ax2.grid(color='gray', linestyle='--', linewidth=0.2)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(0.0025))
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(600))

    plt.tight_layout()
    #guardar_figura("comparativa_trazas_dark")
    plt.show()
    """
    # ===================================
    # Subplots de Pulsos Medios (con vs sin offset)
    # ===================================
    """
    mean_light = np.mean(light_dataset, axis=0)
    mean_dark = np.mean(dark_dataset, axis=0)

    mean_light_sin_offset = np.mean(trazas_light_sin_offset, axis=0)
    mean_dark_sin_offset = np.mean(trazas_dark_sin_offset, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

    # izquierda: Con offset
    ax1.plot(mean_light, label="Light (Con offset)", color="orange")
    ax1.plot(mean_dark, label="Background (Con offset)", color="black")
    ax1.axvline(x=ventana_ini, color='green', linestyle='--', label='Ventana inicio')
    ax1.axvline(x=ventana_fin, color='red', linestyle='--', label='Ventana fin')
    ax1.set_title("Pulso medio CON offset")
    ax1.set_ylabel("Vout (V)")
    ax1.set_xlabel("Muestras")
    ax1.grid(color='gray', linestyle='--', linewidth=0.2)
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.0025))
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(600))
    ax1.legend()

    # derecha: Sin offset
    ax2.plot(mean_light_sin_offset, label="Light (Sin offset)", color="orange")
    ax2.plot(mean_dark_sin_offset, label="Background (Sin offset)", color="black")
    ax2.axvline(x=ventana_ini, color='green', linestyle='--', label='Ventana inicio')
    ax2.axvline(x=ventana_fin, color='red', linestyle='--', label='Ventana fin')
    ax2.set_title("Pulso medio SIN offset (Baseline corregido)")
    ax2.set_ylabel("Vout (V)")
    ax2.set_xlabel("Muestras")
    ax2.grid(color='gray', linestyle='--', linewidth=0.2)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(0.0025))
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(600))
    ax2.legend()

    plt.tight_layout()
    #guardar_figura("estudio_pulso_medio_ventana")
    plt.show()
    """
    return trazas_light_sin_offset, trazas_dark_sin_offset

def seleccionar_ventana_muestras(LIGHT_PULSES, DARK_PULSES, n_samples, inicio, fin):
    """
    OBJ: A partir de las trazas sin offset, se selecciona una ventana de muestras.
    PARAMS:
        n_samples  : (int)Número de muestras a recortar.
        inicio  :  (int)Índice de inicio de la ventana (incluido).
        fin     :  (int)Índice de fin de la ventana (excluido).
    RETURN:
        light_pulses  : (np.ndarray) Trazas recortadas con offset eliminado.
        dark_pulses   : (np.ndarray) Trazas recortadas con offset eliminado.
    """
    assert inicio >= 0, "El índice de inicio debe ser >= 0."
    assert fin <= len(LIGHT_PULSES[0]), (
        f"El índice fin ({fin}) supera la longitud de la traza ({len(LIGHT_PULSES[0])})."
    )
    assert fin <= len(DARK_PULSES[0]), (
        f"El índice fin ({fin}) supera la longitud de la traza ({len(DARK_PULSES[0])})."
    )
    assert inicio < fin, "El índice inicio debe ser menor que fin."

    trazas_light = []
    trazas_dark = []
    trazas_light_test = []
    trazas_dark_test = []

    for traza in LIGHT_PULSES[:n_samples]:
        trazas_light.append(traza[inicio:fin])
    for traza in DARK_PULSES[:n_samples]:
        trazas_dark.append(traza[inicio:fin])
    for traza in LIGHT_PULSES[n_samples:n_samples+500]: #SOLO PARA TESTING
        trazas_light_test.append(traza[inicio:fin])
    for traza in DARK_PULSES[n_samples:n_samples+500]: #SOLO PARA TESTING
        trazas_dark_test.append(traza[inicio:fin])

    input_len = fin - inicio
    print(f"Ventana seleccionada: [{inicio}:{fin}]")
    print(f"Longitud de traza resultante: {input_len} muestras "
          f"({input_len / 50:.1f} µs a 50 MHz)")
    
    # ===================================
    # Primeras trazas LIGHT recortadas
    # ===================================
    # separación dinámica de marcas del eje X

    #TESTING
    """
    step_ticks = max(1, input_len // 5)

    plt.figure(figsize=(12, 6))
    for i in range(n_samples):
        plt.plot(trazas_light[i], alpha=0.7)

    plt.title(f"Primeras {n_samples} trazas LIGHT (en ventana)")
    plt.xlabel("Muestras (relativas a la ventana)")
    plt.ylabel("Vout (V)")
    plt.grid(color='gray', linestyle='--', linewidth=0.2)
    ax = plt.gca()
    ax.yaxis.set_major_locator(ticker.MultipleLocator(25))
    ax.xaxis.set_major_locator(ticker.MultipleLocator(step_ticks))
    plt.show()

    # ===================================
    # Primeras trazas DARK recortadas
    # ===================================

    plt.figure(figsize=(12, 6))
    for i in range(n_samples):
        plt.plot(trazas_dark[i], alpha=0.7)

    plt.title(f"Primeras {n_samples} trazas DARK (en ventana)")
    plt.xlabel("Muestras (relativas a la ventana)")
    plt.ylabel("Vout (V)")
    plt.grid(color='gray', linestyle='--', linewidth=0.2)

    ax = plt.gca()
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.0025))
    ax.xaxis.set_major_locator(ticker.MultipleLocator(step_ticks))
    plt.show()
    
    # ===================================
    # Pulsos medios
    # ===================================

    mean_light = np.mean(trazas_light, axis=0)
    mean_dark = np.mean(trazas_dark, axis=0)

    plt.figure(figsize=(12, 6))
    plt.plot(mean_light, label="Light (en ventana)", color="orange")
    plt.plot(mean_dark, label="Background (en ventana)", color="black")

    plt.title("Pulso medio recortado en la ventana de interés")
    plt.ylabel("Vout (V)")
    plt.xlabel("Muestras (relativas a la ventana)")
    plt.grid(color='gray', linestyle='--', linewidth=0.2)

    ax = plt.gca()
    ax.xaxis.set_major_locator(ticker.MultipleLocator(step_ticks))
    plt.legend()
    plt.show()
    """
    return np.array(trazas_light), np.array(trazas_dark), np.array(trazas_light_test), np.array(trazas_dark_test)

def entrenar_modelo_cnn(X_light,X_dark,X_light_test,X_dark_test):
    """
    OBJ: llama a funciones auxiliares para entrenar el modelo CNN 
        de clasificación binaria.
    PARAMS:
        X_light : (np.ndarray) Pulsos LIGHT de entrenamiento.
        X_dark : (np.ndarray) Pulsos DARK de entrenamiento.
        X_light_test : (np.ndarray) Pulsos LIGHT de test.
        X_dark_test : (np.ndarray) Pulsos DARK de test.
    RETURNS:
        model : (tf.keras.Model) Modelo CNN entrenado.
        history : (tf.keras.callbacks.History) Historial de entrenamiento.
        X_test : (np.ndarray) Conjunto de test para evaluación.
        y_test : (np.ndarray) Etiquetas de test para evaluación.
    """
    print("\n[Entrenamiento CNN Binaria]")

    X_train, X_val, X_test, y_train, y_val, y_test = preparar_datos_cnn_binaria(X_light, X_dark, X_light_test, X_dark_test)
    model = build_cnn(input_shape= X_train.shape[1:])
    print(f"Train: {X_train.shape} | Val: {X_val.shape}")
    history =model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=CNN_BATCH_SIZE,
        shuffle=True
        )
    model.summary()

    print("Entrenamiento de la red CNN completado.")

    return model, history, X_test, y_test

def preparar_datos_cnn_binaria(X_light, X_dark, X_light_test,
                    X_dark_test, val_size=0.2, random_state=42):
    """
    OBJ:Preparar los conjuntos de entrenamiento,
        validación y test para la CNN binaria.
    PARAMS:
        X_light : (np.ndarray)Pulsos LIGHT de entrenamiento.
        X_dark : (np.ndarray)Pulsos DARK de entrenamiento.
        X_light_test : (np.ndarray)Pulsos LIGHT de test.
        X_dark_test : (np.ndarray)Pulsos DARK de test.
        val_size : (float)Porcentaje destinado a validación.
        random_state : (int)Semilla para reproducibilidad.
    RETURNS:
        X_train, X_val, X_test,
        y_train, y_val, y_test
    """

    # Variables dependientes
    y_light = np.zeros(len(X_light), dtype=int)
    y_dark = np.ones(len(X_dark), dtype = int)
    y_light_test = np.zeros(len(X_light_test), dtype=int)
    y_dark_test = np.ones(len(X_dark_test), dtype=int)

    # Combinar conjuntos
    X = np.concatenate([X_light, X_dark], axis=0)
    X_test = np.concatenate([X_light_test, X_dark_test],axis=0)
    y = np.concatenate([y_light, y_dark],axis=0)
    y_test = np.concatenate([y_light_test, y_dark_test],axis=0)

    #Normalización (pruebas)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)[..., np.newaxis] #train
    X_test = scaler.transform(X_test)[..., np.newaxis] #test

    # Division y Shuffle
    X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=val_size,
            stratify=y,
            random_state=random_state)
    
    #Shuffle del conjunto de testing
    indices_test = np.random.permutation(len(X_test))
    X_test = X_test[indices_test]
    y_test = y_test[indices_test]

    
    #indices = np.random.permutation(len(X))
    #X = X[indices]
    #y = y[indices]

    # Normalización (test con las estadísticas de train)
    #mean_train = np.mean(X)
    #std_train = np.std(X)
    #X = ((X - mean_train) / std_train)[..., np.newaxis]
    #X_test = ((X_test - mean_train) / std_train)[..., np.newaxis]

    # Resumen
    print("\n===================================")
    print(" PREPARACIÓN CNN BINARIA")
    print("===================================")

    print(f"X_train: {X_train.shape}")
    print(f"X_val  : {X_val.shape}")
    print(f"X_test : {X_test.shape}")

    print(f"y_train: {y_train.shape}")
    print(f"y_val  : {y_val.shape}")
    print(f"y_test : {y_test.shape}")

    return (X_train, X_val, X_test, y_train, y_val, y_test)

def build_cnn(input_shape):

    model = models.Sequential()

    initializer = initializers.GlorotUniform()

    # Capas convolucionales
    for i in range(CNN_NUM_CONV_LAYERS):
        if i == 0:
            model.add(layers.Conv1D(
                filters=CNN_NUM_FILTERS,
                kernel_size=CNN_KERNEL_SIZE,
                activation='tanh',
                kernel_initializer=initializer,
                input_shape=input_shape
            ))
        else:
            model.add(layers.Conv1D(
                filters=CNN_NUM_FILTERS,
                kernel_size=CNN_KERNEL_SIZE,
                activation='tanh',
                kernel_initializer=initializer
            ))

        model.add(layers.MaxPooling1D(pool_size=2))

    model.add(layers.Flatten())

    # Capas densas
    units = CNN_DENSE_INITIAL_UNITS
    for _ in range(CNN_NUM_DENSE_LAYERS):
        model.add(layers.Dense(
            units,
            activation='relu',
            kernel_initializer=initializer
        ))
        model.add(layers.Dropout(CNN_DROPOUT_RATE))
        units = units // 2

    # Salida binaria final
    model.add(layers.Dense(1, activation='sigmoid'))

    # Compilación
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CNN_LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

def evaluar_cnn(model, history, X_test_cnn, y_test_cnn):

    plt.plot(history.history['accuracy'], label='training accuracy')
    plt.plot(history.history['val_accuracy'], label = 'val_accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.ylabel('Accuracy')
    plt.ylim([0.5, 1])
    #guardar_figura("cnn_binaria_curva_accuracy")
    plt.show()
    print("\n")
    loss, accuracy = model.evaluate(X_test_cnn, y_test_cnn)

    print(f"Validation accuracy: {accuracy:.4f}")
    print("\n")

    # Predicciones
    y_proba = model.predict(X_test_cnn, verbose=0).flatten()
    y_pred = (y_proba >= 0.5).astype(int)
    # Informe
    print(classification_report(y_test_cnn,y_pred,target_names=["Light", "Dark"]))

    # Matriz de confusión
    cm = confusion_matrix(y_test_cnn.astype(int), y_pred)

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Light", "Dark"],
        yticklabels=["Light", "Dark"]
    )

    plt.ylabel("Etiqueta real")
    plt.xlabel("Etiqueta predicha")
    plt.title("Matriz de confusión — CNN Binaria")

    plt.tight_layout()
    #guardar_figura("cnn_binaria_matriz_confusion")
    plt.show()
    print("\n")
    # ROC (y_proba ya es P(Dark=1=anomalía), igual que y_test_cnn)
    fpr_cnn, tpr_cnn, thresholds = roc_curve(
        y_test_cnn,
        y_proba
    )

    roc_auc_cnn = auc(fpr_cnn, tpr_cnn)

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr_cnn,
        tpr_cnn,
        color="steelblue",
        linewidth=2,
        label=f"CNN Binaria (AUC={roc_auc_cnn:.3f})"
    )

    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)

    plt.xlabel("Tasa de falsos positivos")
    plt.ylabel("Tasa de verdaderos positivos")
    plt.title("Curva ROC — CNN Binaria")

    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    #guardar_figura("cnn_binaria_roc")
    plt.show()

    return y_proba, y_pred, roc_auc_cnn, fpr_cnn, tpr_cnn

# ============================================================
# BLOQUE FUNCIONES DE LOS AUTOENCODERS
# ============================================================

def prepara_datos_autoencoder(X_light, X_dark, X_light_test, X_dark_test, modelo):
    """
    OBJ: Prepara los conjuntos de entrenamiento y test para los autoencoders.
    PARAMS:
        X_light : (np.ndarray) Conjunto de datos LIGHT para entrenamiento (incluido Validacion).
        X_dark : (np.ndarray) Conjunto de datos DARK para entrenamiento (incluido Validacion).
        X_light_test : (np.ndarray) Conjunto de datos LIGHT para test.
        X_dark_test : (np.ndarray) Conjunto de datos DARK para test.
        modelo : (str) Tipo de autoencoder a entrenar ("light", "dark" o "combined").
    RETURNS:
        X_train, X_test, y_test
    """
    
    # combinar conjuntos de test
    X_test = np.concatenate([X_light_test, X_dark_test], axis=0)

    # asignar conjuntos de entrenamiento y etiquetas según el tipo de modelo
    if modelo in ["light", "combined"]:
        # señal señal normal (light): 0, anómala (dark) : 1
        y_test = np.concatenate([np.zeros(len(X_light_test), dtype=int), np.ones(len(X_dark_test), dtype=int)], axis=0)
        if modelo == "light":
            X_base = X_light
        else: # combined
            X_combined = np.concatenate([X_light, X_dark], axis=0)
            X_base = X_combined
    elif modelo == "dark":
        # señal normal (dark): 0, anómala (light) : 1
        y_test = np.concatenate([np.ones(len(X_light_test), dtype=int), np.zeros(len(X_dark_test), dtype=int)], axis=0)
        X_base = X_dark
    else:
        raise ValueError("Modelo no reconocido. Debe ser 'light', 'dark' o 'combined'.")

    # división del conjunto de entrenamiento en train y validation (sobre datos
    # SIN normalizar, para que el scaler no vea nunca los datos de validación)
    X_train_raw, X_val_raw = train_test_split(X_base, test_size=0.2, random_state=42)

    # normalización: el scaler se ajusta solo con train y se reutiliza para
    # validación y test (sin fuga de información)
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw)[..., np.newaxis]
    X_val   = scaler.transform(X_val_raw)[..., np.newaxis]
    X_test  = scaler.transform(X_test)[..., np.newaxis]

    #Shuffle del conjunto de testing
    indices_test = np.random.permutation(len(X_test))
    X_test = X_test[indices_test]
    y_test = y_test[indices_test]

    return X_train, X_val, X_test, y_test

def build_autoencoder(input_len):
    """
    OBJ:
        Autoencoder convolucional 1D con adaptación automática de la
        longitud de entrada mediante ZeroPadding y Cropping.

    PARAMS:
        input_len  : número de muestras por traza.

    RETURN:
        autoencoder, encoder
    """

    # -------------------------------------------------
    # Padding automático para que la longitud sea
    # múltiplo de 2^3 = 8 (3 MaxPooling1D)
    # -------------------------------------------------

    padding = (8 - input_len % 8) % 8
    padded_len = input_len + padding

    inputs = Input(shape=(input_len, 1), name="encoder_input")

    x = inputs

    if padding > 0:
        x = layers.ZeroPadding1D((0, padding), name="input_padding")(x)

    # ENCODER
    x = layers.Conv1D(32, kernel_size=7, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(16, kernel_size=5, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(8, kernel_size=3, activation="relu", padding="same")(x)

    x = layers.MaxPooling1D(2)(x)

    shape_before_flatten = tf.keras.backend.int_shape(x)[1:]

    x = layers.Flatten()(x)

    bottleneck = layers.Dense(LATENT_DIM,activation="relu",name="bottleneck")(x)

    # DECODER

    x = layers.Dense(shape_before_flatten[0] * shape_before_flatten[1],activation="relu")(bottleneck)
    x = layers.Reshape(shape_before_flatten)(x)
    x = layers.Conv1DTranspose(8,kernel_size=3,activation="relu",padding="same")(x)
    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1DTranspose(16,kernel_size=5,activation="relu",padding="same")(x)
    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1DTranspose(32,kernel_size=7,activation="relu",padding="same")(x)
    x = layers.UpSampling1D(2)(x)

    outputs = layers.Conv1D(
        1,
        kernel_size=1,
        activation="linear",
        padding="same",
        name="decoder_output"
    )(x)

    # -------------------------------------------------
    # Elimina automáticamente el padding añadido
    # -------------------------------------------------

    if padding > 0:
        outputs = layers.Cropping1D(cropping=(0, padding),name="output_cropping")(outputs)

    autoencoder = Model(inputs,outputs,name="autoencoder")
    autoencoder.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5.2e-4),loss="mae")

    encoder = Model(inputs,bottleneck,name="encoder")

    return autoencoder, encoder

def entrenar_autoencoders(X_light, X_dark, X_light_test, X_dark_test):
    """
    OBJ: Entrena tres autoencoders: uno para pulsos LIGHT, otro para pulsos DARK y un tercero para ambos combinados.
    PARAMS: X_light, X_dark, X_light_test, X_dark_test
    RETURNS: Diccionario con los resultados de cada autoencoder."""

    """
    PARA EL AUTOENCODER COMBINED, SE COMBINA EL CONJUNTO DE DATOS LIGHT+DARK PARA SU ENTRENAMIENTO
    LA SUMA DE AMBOS CONJUNTOS DOBLA EL CONJUNTO DE ENTRENAMIENTO CON RESPECTO A LOS AUTOENCODERS LIGHT
    Y DARK POR SEPARADO, POR TANTO SE PERDERÍA LA OBJETIVIDAD DEL EXPERIMENTO.
    """
    resultados = {
            "light": entrenar_autoencoder_light(X_light, X_dark, X_light_test, X_dark_test),
            "dark": entrenar_autoencoder_dark(X_light, X_dark, X_light_test, X_dark_test),
            "combined": entrenar_autoencoder_combined(X_light, X_dark, X_light_test, X_dark_test)
            }

    return resultados

def entrenar_autoencoder_light(X_light, X_dark, X_light_test, X_dark_test):

    autoencoder_light, encoder_light = build_autoencoder(X_light.shape[1])
    autoencoder_light.summary()
    X_train, X_val, X_test, y_test = prepara_datos_autoencoder(X_light, X_dark, X_light_test, X_dark_test, modelo="light")
    print(f"Train light: {X_train.shape} | Val light: {X_val.shape}")
    history_light = autoencoder_light.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    print("Fin entrenamiento Autoencoder Light")

    return {"autoencoder": autoencoder_light,
            "encoder": encoder_light,
            "history": history_light,
            "X_train": X_train,
            "X_val": X_val,
            "X_test": X_test,
            "y_test": y_test #etiquetas de test para evaluación
            }

def entrenar_autoencoder_dark(X_light, X_dark, X_light_test, X_dark_test):
    autoencoder_dark, encoder_dark = build_autoencoder(X_light.shape[1])
    autoencoder_dark.summary()
    X_train, X_val, X_test, y_test = prepara_datos_autoencoder(X_light, X_dark, X_light_test, X_dark_test, modelo="dark")
    print(f"Train dark: {X_train.shape} | Val dark: {X_val.shape}")
    history_dark = autoencoder_dark.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    print("Fin entrenamiento Autoencoder Dark")
    return {"autoencoder": autoencoder_dark,
            "encoder": encoder_dark,
            "history": history_dark,
            "X_train": X_train,
            "X_val": X_val,
            "X_test": X_test,
            "y_test": y_test #etiquetas de test para evaluación
            }

def entrenar_autoencoder_combined(X_light, X_dark, X_light_test, X_dark_test):
    
    autoencoder_combined, encoder_combined = build_autoencoder(X_light.shape[1])
    autoencoder_combined.summary()
    """mitad = len(X_light) // 2 #dark tiene el mismo tamaño
        X_light = X_light[:mitad]
        X_dark  =  X_dark[:mitad]"""
    X_combined_train, X_combined_val, X_combined_test_norm, y_combined_test = prepara_datos_autoencoder(X_light, X_dark, X_light_test, X_dark_test, modelo="combined")
    print(f"Train combined: {X_combined_train.shape} | Val combined: {X_combined_val.shape}")
    history_combined = autoencoder_combined.fit(
        X_combined_train, X_combined_train,
        validation_data=(X_combined_val, X_combined_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    print("Fin entrenamiento Autoencoder Light + Dark")
    return {"autoencoder": autoencoder_combined,
            "encoder": encoder_combined,
            "history": history_combined,
            "X_train": X_combined_train,
            "X_val": X_combined_val,
            "X_test": X_combined_test_norm,
            "y_test": y_combined_test #etiquetas de test para evaluación
            }

def evaluar_autoencoders(resultados):

    # ========== FUNCIONES DE PERDIDA DE CADA AUTOENCODER =============
    funciones_perdida_autoencoders(resultados["light"]["history"], resultados["dark"]["history"], resultados["combined"]["history"])
    # == ERROR DE RECONSTRUCCION SOBRE X_val para posterior threshold ==
    errores_validacion = calcular_error_reconstruccion_autoencoders(resultados)
    resultados_roc = deteccion_anomalias(errores_validacion, resultados)

    # Mejor variante (mayor AUC), la que se usará como "el Autoencoder" en
    # la comparación final de todos los modelos (opción 10 del menú) —
    # mismo criterio que evaluar_gmm().
    mejor_variante = max(resultados_roc, key=lambda k: resultados_roc[k]["auc"])
    r_mejor = resultados_roc[mejor_variante]
    print(f"Mejor variante de Autoencoder: {r_mejor['titulo']} (AUC={r_mejor['auc']:.3f})")

    return {
        "roc_auc_ae": r_mejor["auc"],
        "fpr_ae": r_mejor["fpr"],
        "tpr_ae": r_mejor["tpr"],
        "nombre_mejor_ae": r_mejor["titulo"],
    }

def funciones_perdida_autoencoders(history_light, history_dark, history_combined):
    """
    OBJ: Representa las funciones de pérdida de cada autoencoder.
    PARAMS:
        history_light : (History) Historial de entrenamiento del autoencoder light.
        history_dark : (History) Historial de entrenamiento del autoencoder dark.
        history_combined : (History) Historial de entrenamiento del autoencoder combinado.
    RETURNS:
        None
    """
    
    # FUNCIONES DE PERDIDA DE CADA AUTOENCODER
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    configs = [
        (history_light, 'Autoencoder — Solo Light',     'orange'),
        (history_dark,  'Autoencoder — Solo Dark',      'steelblue'),
        (history_combined,  'Autoencoder — Light + Dark',   'seagreen'),]

    for ax, (hist, title, color) in zip(axes, configs):
        ax.plot(hist.history['loss'],     color=color, label='Train')
        ax.plot(hist.history['val_loss'], color=color, linestyle='--', label='Val')
        ax.set_title(title)
        ax.set_xlabel('Época')
        ax.set_ylabel('MAE')
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=10))
        ax.legend()
        ax.grid(True, linewidth=0.4)

    plt.tight_layout()
    guardar_figura("autoencoders_curvas_perdida")
    plt.show()

def error_reconstruccion(modelo, X):
    """MAE por muestra.
    PARAMS:
        modelo : (keras.Model) Autoencoder entrenado.
        X : (np.ndarray) Conjunto de datos a evaluar.
    RETURNS:
        errores : (np.ndarray) Error de reconstrucción por muestra.
        X_pred : (np.ndarray) Reconstrucción de X por el autoencoder."""
    X_pred = modelo.predict(X, verbose=0)
    return np.mean(np.abs(X - X_pred), axis=(1, 2)), X_pred

def calcular_error_reconstruccion_autoencoders(resultados):
    """
    OBJ: Calcula el error de reconstrucción de cada autoencoder sobre su conjunto de validación
    PARAMS:
        resultados : (dict) Diccionario con los resultados de cada autoencoder.
    RETURNS:
        errores_autoencoders : (dict) Diccionario con los errores de reconstrucción de cada autoencoder.
    """
    # --- Autoencoder light ---
    err_reconstruccion_light, X_light_pred_onLight = error_reconstruccion(resultados["light"]["autoencoder"], resultados["light"]["X_val"])
    # --- Autoencoder dark ---
    err_reconstruccion_dark, X_dark_pred_onDark = error_reconstruccion(resultados["dark"]["autoencoder"], resultados["dark"]["X_val"])
    # --- Autoencoder combined ---
    err_reconstruccion_combined, X_combined_pred_onCombined = error_reconstruccion(resultados["combined"]["autoencoder"], resultados["combined"]["X_val"])

    errores_autoencoders = {
        "light": {"err_val": err_reconstruccion_light, "X_pred": X_light_pred_onLight},
        "dark": {"err_val": err_reconstruccion_dark, "X_pred": X_dark_pred_onDark},
        "combined": {"err_val": err_reconstruccion_combined, "X_pred": X_combined_pred_onCombined}
    }

    return errores_autoencoders

def deteccion_anomalias(errores_autoencoders, resultados):
    """
    OBJ: Detección de anomalías mediante el cálculo del error de reconstrucción
         y la comparación con un umbral (threshold) para cada autoencoder. Se reprsentan también
         otras medidas de rendimiento de cada autoencoder.
    PARAMS:
        errores_autoencoders : (dict) Diccionario con los errores de reconstrucción de cada autoencoder.
        resultados : (dict) Diccionario con los resultados de cada autoencoder.
    RETURNS:
        resultados_roc : (dict) por variante, con fpr/tpr/auc/titulo (salida de curva_roc_y_AUC()
                          para cada una), para poder elegir después la mejor variante.
    """
    # Calcular el umbral (threshold) para cada autoencoder
    thresholds = {}
    for variante in errores_autoencoders.keys():
        thresholds[variante] = np.percentile(errores_autoencoders[variante]["err_val"], PERCENTILE_THRESHOLD)

    # Evaluar el rendimiento de cada autoencoder en el conjunto de test
    resultados_roc = {}
    for variante in errores_autoencoders.keys():
        X_test = resultados[variante]["X_test"]
        y_test = resultados[variante]["y_test"]
        err_reconstruccion_test, _ = error_reconstruccion(resultados[variante]["autoencoder"], X_test) #el segundo elemento es la reconstruccion, que no la necesitamos aquí

        # Predicciones basadas en el umbral
        y_pred = (err_reconstruccion_test > thresholds[variante]).astype(int)
        # Informe de clasificación
        print(f"\nInforme de clasificación para Autoencoder {variante.capitalize()}:")
        print(classification_report(y_test, y_pred, target_names=["Normal", "Anomalía"]))
        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy:.3f}")
        # Histograma de errores de reconstruccion sobre X_test
        histograma_error_reconstruccion(err_reconstruccion_test, y_test, thresholds[variante], f"Histograma — Autoencoder {variante.capitalize()}")
        # Matriz de confusión
        matriz_confusion(y_test, y_pred, f"Matriz de confusión — Autoencoder {variante.capitalize()}")
        # Curva ROC
        titulo_variante = f"Autoencoder {variante.capitalize()}"
        fpr, tpr, roc_auc_variante = curva_roc_y_AUC(y_test, err_reconstruccion_test, f"Curva ROC — {titulo_variante}")
        resultados_roc[variante] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc_variante, "titulo": titulo_variante}

    return resultados_roc

def matriz_confusion(y_true, y_pred, title):
    """
    OBJ: Representa la matriz de confusión.
    PARAMS:
        y_true : (np.ndarray) Etiquetas verdaderas.
        y_pred : (np.ndarray) Etiquetas predichas.
        title : (str) Título de la gráfica.
        labels : (list) Lista de etiquetas para los ejes.
    RETURNS:
        None
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Anomalía"],
        yticklabels=["Normal", "Anomalía"]
    )
    plt.ylabel("Etiqueta real")
    plt.xlabel("Etiqueta predicha")
    plt.title(title)
    plt.tight_layout()
    guardar_figura(f"{title.replace(' ', '_').lower()}_matriz_confusion")
    plt.show()

def curva_roc_y_AUC(y_true, y_scores, title):
    """
    OBJ: Representa la curva ROC y calcula el AUC.
    PARAMS:
        y_true : (np.ndarray) Etiquetas verdaderas.
        y_scores : (np.ndarray) Puntuaciones de predicción.
        title : (str) Título de la gráfica.
    RETURNS:
        fpr, tpr : (np.ndarray) Puntos de la curva ROC.
        roc_auc : (float) Área bajo la curva ROC.
    """
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='seagreen', linewidth=2, label=f'ROC curve (AUC={roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
    plt.xlabel('Tasa de falsos positivos')
    plt.ylabel('Tasa de verdaderos positivos')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    guardar_figura(f"{title.replace(' ', '_').lower()}_roc")
    plt.show()

    return fpr, tpr, roc_auc

def comparar_roc_autoencoders(errores_autoencoders):
    """
    OBJ: Calcular y comparar la curva ROC/AUC de las 3 variantes de
         autoencoder (Solo Light, Solo Dark, Light+Dark), para poder ver
         qué variante discrimina mejor antes de pasar a la comparación
         final de todos los modelos (opción 10 del menú).
    PARAMS:
        errores_autoencoders : (dict) salida de
            calcula_error_reconstruccion_autoencoders().
    RETURNS:
        resultados_roc : (dict) por variante, con fpr/tpr/auc/titulo.
        mejor_variante : (str) clave ("light"/"dark"/"combined") de la
                          variante con mayor AUC.
    """
    colores_ae = {'light': 'orange', 'dark': 'steelblue', 'combined': 'seagreen'}

    resultados_roc = calcular_roc_autoencoders(errores_autoencoders)

    plt.figure(figsize=(7, 6))
    for variante, r in resultados_roc.items():
        plt.plot(r["fpr"], r["tpr"], color=colores_ae[variante], linewidth=2,
                  label=f'{r["titulo"]} (AUC={r["auc"]:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
    plt.xlabel('Tasa de falsos positivos')
    plt.ylabel('Tasa de verdaderos positivos')
    plt.title('Comparación de las 3 variantes de Autoencoder')
    plt.legend(loc='lower right')
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    #guardar_figura("autoencoders_roc_comparacion_variantes")
    plt.show()

    mejor_variante = max(resultados_roc, key=lambda k: resultados_roc[k]["auc"])
    print(f"Mejor variante de Autoencoder: {resultados_roc[mejor_variante]['titulo']} "
          f"(AUC={resultados_roc[mejor_variante]['auc']:.3f})")

    return resultados_roc, mejor_variante

def histograma_error_reconstruccion(err_reconstruccion_test, y_test, threshold, title, xlabel='Error de reconstrucción (MAE)'):
    """
    OBJ: Representa el histograma del score de test (error de reconstrucción,
         log-verosimilitud, etc.) separado por clase real, con el umbral marcado.
    PARAMS:
        err_reconstruccion_test : (np.ndarray) Score sobre el conjunto de test.
        y_test : (np.ndarray) Etiquetas verdaderas del conjunto de test.
        threshold : (float) Umbral para la detección de anomalías.
        title : (str) Título de la gráfica.
        xlabel : (str) Etiqueta del eje X (depende de qué score se esté representando).
    RETURNS:
        None
    """
    plt.figure(figsize=(7, 6))
    plt.hist(err_reconstruccion_test[y_test == 0], bins=30, alpha=0.5, label='Normal', color='orange')
    plt.hist(err_reconstruccion_test[y_test == 1], bins=30, alpha=0.5, label='Anomalía', color='steelblue')
    plt.axvline(threshold, color='red', linestyle='--', label=f'Threshold ({threshold:.3f})')
    plt.xlabel(xlabel)
    plt.ylabel('Frecuencia')
    plt.title(title)
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    guardar_figura(f"{title.replace(' ', '_').lower()}_histograma_error_reconstruccion")
    plt.show()

def calcular_roc_autoencoders(errores_autoencoders):
    """
    OBJ: Calcular fpr/tpr/AUC de las 3 variantes de autoencoder a partir de
         sus errores de reconstrucción, teniendo en cuenta que la clase
         considerada "anomalía" depende de con qué clase se entrenó cada
         variante (igual criterio que evaluar_gmm(): con Light se entrena
         para reconocer Light como normal y Dark como anomalía; con Dark,
         al revés; con Light+Dark no hay clase "no vista", se reporta con
         Dark como anomalía a modo de referencia). Función pura (sin
         gráficas), reutilizada tanto por comparar_roc_autoencoders() como
         por comparar_modelos().
    PARAMS:
        errores_autoencoders : (dict) salida de
            calcula_error_reconstruccion_autoencoders().
    RETURNS:
        resultados_roc : (dict) por variante, con fpr/tpr/auc/titulo.
    """
    etiquetas_ae = {'light': 'Autoencoder Solo Light',
                     'dark': 'Autoencoder Solo Dark',
                     'combined': 'Autoencoder Light+Dark'}
    clase_anomala_ae = {'light': 'dark', 'dark': 'light', 'combined': 'dark'}

    resultados_roc = {}
    for variante, errores in errores_autoencoders.items():
        err_on_light = errores["err_on_light"]
        err_on_dark  = errores["err_on_dark"]

        scores = np.concatenate([err_on_light, err_on_dark])
        if clase_anomala_ae[variante] == 'dark':
            labels = np.concatenate([np.zeros(len(err_on_light)), np.ones(len(err_on_dark))])
        else:
            labels = np.concatenate([np.ones(len(err_on_light)), np.zeros(len(err_on_dark))])

        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)
        resultados_roc[variante] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc, "titulo": etiquetas_ae[variante]}

    return resultados_roc

# =============================================
# SCATTER PLOTS DEL ESPACIO LATENTE (PCA 2D)
# =============================================
def visualizar_scatterplots_autoencoders(resultados):
    """
    OBJ: Dibuja el espacio latente de los tres autoencoders.
    """

    scatter_latente(
        resultados["light"]["encoder"],
        resultados["light"]["X_train"],
        resultados["light"]["X_test"],
        "Espacio latente — Entrenado con Light",
        "scatter_latente_light"
    )

    scatter_latente(
        resultados["dark"]["encoder"],
        resultados["dark"]["X_train"],
        resultados["dark"]["X_test"],
        "Espacio latente — Entrenado con Dark",
        "scatter_latente_dark"
    )

    scatter_latente(
        resultados["combined"]["encoder"],
        resultados["combined"]["X_train"],
        resultados["combined"]["X_test"],
        "Espacio latente — Entrenado con Light + Dark",
        "scatter_latente_combinado"
    )

def scatter_latente(encoder, X_light, X_dark, titulo, nombre_archivo):
    z_light = encoder.predict(X_light, verbose=0)
    z_dark  = encoder.predict(X_dark,  verbose=0)

    z_all = np.vstack([z_light, z_dark])
    pca   = PCA(n_components=2)
    z_2d  = pca.fit_transform(z_all)

    varianza = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.scatter(z_2d[:len(z_light), 0], z_2d[:len(z_light), 1],
               c='orange', alpha=0.3, s=12, label='Light', zorder=3)
    ax.scatter(z_2d[len(z_light):, 0], z_2d[len(z_light):, 1],
               c='black',  alpha=0.15, s=12, label='Dark', zorder=3)

    ax.set_xlabel(f'PC1 ({varianza[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({varianza[1]*100:.1f}%)')
    ax.set_title(titulo)
    ax.legend()

    # Cuadrícula más densa (espaciado adaptado al rango real de cada gráfica,
    # en vez de un paso fijo que puede saturar el eje si el rango es amplio)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=10))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=10))
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    ax.grid(which='major', color='gray',  linestyle='--', linewidth=0.5, zorder=0)
    ax.grid(which='minor', color='gray',  linestyle=':',  linewidth=0.3, zorder=0)

    plt.tight_layout()
    #guardar_figura(nombre_archivo)
    plt.show()

# ==================================================
# === BLOQUE FUNCIONES DE ENTRENAMIENTO PARA GMM ===
# ==================================================
 
def normalizar_caracteristicas(F_train, F_test=None):
    """
    OBJ:Normalizar las características utilizando únicamente
        las estadísticas del conjunto de entrenamiento.
    PARAMS:
        F_train : (np.ndarray) Características de entrenamiento.
        F_test : (np.ndarray) opcional Características de test.
    RETURNS:
        Si F_test es None: F_train_norm, scaler
        Si F_test no es None: F_train_norm, F_test_norm, scaler
    """

    scaler = StandardScaler()
    F_train_norm = scaler.fit_transform(F_train)
    if F_test is None:
        return F_train_norm, scaler
    F_test_norm = scaler.transform(F_test)

    return F_train_norm, F_test_norm, scaler

def extraer_caracteristicas(pulsos):
    """
    OBJ: Extraer un vector reducido de características para el GMM.
    PARAMS:
        pulsos :(np.ndarray) Conjunto de trazas.
    RETURNS:
        features:(np.ndarray) de forma (N, 3)
    """

    features = []

    """Características:
        - v_min      : amplitud mínima del pulso.
        - tau_rise   : tiempo entre el 10% y el 90% de la amplitud.
        - tau_decay  : tiempo de recuperación desde el mínimo hasta el 10%."""

    for traza in pulsos:

        # Amplitud mínima
        v_min = np.min(traza)
        idx_min = np.argmin(traza)

        # Tiempo de bajada (10% -> 90%)
        flanco_bajada = traza[:idx_min]
        umbral_10 = 0.1 * v_min
        umbral_90 = 0.9 * v_min
        idxs_10 = np.where(flanco_bajada < umbral_10)[0]
        idxs_90 = np.where(flanco_bajada < umbral_90)[0]
        idx_10 = idxs_10[0] if len(idxs_10) > 0 else idx_min
        idx_90 = idxs_90[0] if len(idxs_90) > 0 else idx_min
        tau_rise = idx_90 - idx_10

        # Tiempo de recuperación
        flanco_subida = traza[idx_min:]
        idxs_rec = np.where(flanco_subida > umbral_10)[0]
        idx_rec = idxs_rec[0] if len(idxs_rec) > 0 else len(flanco_subida) - 1
        tau_decay = idx_rec

        features.append([v_min, tau_rise, tau_decay])

    return np.array(features)

def comparar_bic(F_train, titulo, nombre_figura, max_componentes=10):
    """
    OBJ: Calcular el criterio BIC para distintos números de componentes
         gaussianas y seleccionar el que lo minimiza.
    PARAMS:
        F_train : (np.ndarray) Características normalizadas de entrenamiento.
        titulo : (str) Nombre de la variante (para el título de la gráfica).
        nombre_figura : (str) Nombre de fichero para guardar_figura().
        max_componentes : (int) Número máximo de gaussianas a evaluar.
    RETURNS:
        mejor_k : (int) Número de componentes con el BIC mínimo.
    """
    componentes = range(1, max_componentes + 1)
    bic = []

    for k in componentes:
        gmm = GaussianMixture(n_components=k, 
                              covariance_type='full', 
                              random_state=42, 
                              n_init=5) # Varias inicializaciones para evitar mínimos locales malos del EM
        gmm.fit(F_train)
        bic.append(gmm.bic(F_train))

    plt.figure(figsize=(7, 5))
    plt.plot(componentes, bic, marker='o')
    plt.xlabel('Número de gaussianas')
    plt.ylabel('BIC')
    plt.title(f'Selección del número de gaussianas — {titulo}')
    plt.grid(True)
    plt.tight_layout()
    #guardar_figura(nombre_figura)
    plt.show()

    mejor_k = componentes[bic.index(min(bic))]
    print(f"[{titulo}] Mejor número de gaussianas: {mejor_k} (BIC mínimo: {min(bic):.2f})")

    return mejor_k

def _entrenar_gmm_variante(F_train_norm, titulo, nombre_figura_bic):
    """Selecciona el nº de componentes vía BIC y entrena el GMM final de esa variante."""
    n_components = comparar_bic(F_train_norm, titulo, nombre_figura_bic)

    gmm = GaussianMixture(
        n_components    = n_components,
        covariance_type = 'full',
        random_state    = 42,
        max_iter        = 200,
        n_init          = n_components
    )
    gmm.fit(F_train_norm)

    print(f"=== {titulo} ===")
    print(f"Componentes : {n_components}")
    print(f"Convergencia: {gmm.converged_}")
    print(f"Iteraciones : {gmm.n_iter_}")

    return gmm

def entrenar_gmm(X_light, X_dark, X_light_test, X_dark_test):
    """
    OBJ: Entrena tres GMM (solo Light, solo Dark, y Light+Dark combinado),
         siguiendo el mismo esquema que entrenar_autoencoders(): tres
         variantes independientes, evaluadas después conjuntamente. El
         número de componentes gaussianas de cada variante se selecciona
         automáticamente mediante el criterio BIC (ver comparar_bic()).
    PARAMS:
        X_light, X_dark, X_light_test, X_dark_test : (np.ndarray) Pulsos LIGHT y DARK de entrenamiento y prueba
                           (trazas crudas, sin canal).
    RETURNS:
        resultados : (dict) con el modelo, scaler y características de
                     evaluación (ya normalizadas) de cada variante.
    """
    print("\n[Entrenamiento GMM]")

    # Extracción de características (v_min, tau_rise, tau_decay)
    F_light = extraer_caracteristicas(X_light)
    F_dark  = extraer_caracteristicas(X_dark)
    F_light_test = extraer_caracteristicas(X_light_test)
    F_dark_test  = extraer_caracteristicas(X_dark_test)
    F_both  = np.vstack([F_light, F_dark])

    # Comprobación de NaN/Inf
    print(f"NaN en F_light: {np.isnan(F_light).sum()} | NaN en F_dark: {np.isnan(F_dark).sum()}")
    print(f"Inf en F_light: {np.isinf(F_light).sum()} | Inf en F_dark: {np.isinf(F_dark).sum()}")
    print(f"NaN en F_both: {np.isnan(F_both).sum()} | Inf en F_both: {np.isinf(F_both).sum()}")
    print(f"NaN en F_light_test: {np.isnan(F_light_test).sum()} | NaN en F_dark_test: {np.isnan(F_dark_test).sum()}")
    print(f"Inf en F_light_test: {np.isinf(F_light_test).sum()} | Inf en F_dark_test: {np.isinf(F_dark_test).sum()}")

    X_test = np.vstack([F_light_test, F_dark_test])
    y_true_light = np.concatenate([np.zeros(len(X_light_test), dtype=int), np.ones(len(X_dark_test), dtype=int)], axis=0) #pulsos light (normales-0) y pulsos dark (anomalías-1)
    y_true_dark  = np.concatenate([np.ones(len(X_light_test), dtype=int), np.zeros(len(X_dark_test), dtype=int)], axis=0) # pulsos light (anomalías-1) y pulsos dark (normales-0)
    y_true_combined = np.concatenate([np.zeros(len(X_light_test), dtype=int), np.ones(len(X_dark_test), dtype=int)], axis=0) # pulsos light (normales-0) y pulsos dark (anomalías-1)
    #Primer bloque Light - segundo bloque dark
    #Shuffle del conjunto de testing
    indices_test = np.random.permutation(len(X_test))
    X_test = X_test[indices_test]
    y_true_light = y_true_light[indices_test]
    y_true_dark = y_true_dark[indices_test]
    y_true_combined = y_true_combined[indices_test]

    # División train/val de cada conjunto (sobre las características SIN normalizar,
    # para que el scaler no vea nunca los datos de validación)
    F_light_train_raw, F_light_val_raw = train_test_split(F_light, test_size=0.2, random_state=42)
    F_dark_train_raw,  F_dark_val_raw  = train_test_split(F_dark,  test_size=0.2, random_state=42)
    F_both_train_raw,  F_both_val_raw  = train_test_split(F_both,  test_size=0.2, random_state=42)

    # Normalización: cada variante usa los estadísticos de SU PROPIO conjunto
    # de entrenamiento (ya separado de validación); esos mismos estadísticos
    # se reutilizan para normalizar validación y el test combinado (sin fuga
    # de información).
    F_light_train, F_light_val, scaler_light = normalizar_caracteristicas(F_light_train_raw, F_light_val_raw)
    F_light_test_norm = scaler_light.transform(X_test)
    F_dark_train,  F_dark_val,  scaler_dark  = normalizar_caracteristicas(F_dark_train_raw,  F_dark_val_raw)
    F_dark_test_norm  = scaler_dark.transform(X_test)
    F_both_train,  F_both_val,  scaler_both  = normalizar_caracteristicas(F_both_train_raw,  F_both_val_raw)
    F_both_test_norm  = scaler_both.transform(X_test)

    gmm_light = _entrenar_gmm_variante(F_light_train, "GMM — Solo Light",     "gmm_bic_light")
    gmm_dark  = _entrenar_gmm_variante(F_dark_train,  "GMM — Solo Dark",      "gmm_bic_dark")
    gmm_both  = _entrenar_gmm_variante(F_both_train,  "GMM — Light + Dark",   "gmm_bic_combinado")

    print("Entrenamiento GMM completado.")

    resultados = {
        "light": {
            "modelo": gmm_light,
            "scaler": scaler_light,
            "X_val": F_light_val,
            "X_test": F_light_test_norm,
            "y_true": y_true_light
        },
        "dark": {
            "modelo": gmm_dark,
            "scaler": scaler_dark,
            "X_val": F_dark_val,
            "X_test": F_dark_test_norm,
            "y_true": y_true_dark
        },
        "combined": {
            "modelo": gmm_both,
            "scaler": scaler_both,
            "X_val": F_both_val,
            "X_test": F_both_test_norm,
            "y_true": y_true_combined
        },
    }

    return resultados

def calcular_scores_gmm(gmm, F_light_norm, F_dark_norm):
    """Score de anomalía = log-verosimilitud negada (score alto = más anómalo)."""
    scores_light = -gmm.score_samples(F_light_norm)
    scores_dark  = -gmm.score_samples(F_dark_norm)
    return scores_light, scores_dark

def evaluar_gmm(resultados):
    """
    OBJ: Evalúa las 3 variantes de GMM (solo Light, solo Dark, Light+Dark):
         histogramas de score comparados y curva ROC/AUC de cada una. La
         clase considerada "anomalía" depende de con qué clase se entrenó
         cada variante.
    PARAMS:
        resultados : (dict) salida de entrenar_gmm().
    RETURNS:
        resultados_gmm : (dict) con las claves roc_auc_gmm / fpr_gmm /
                          tpr_gmm / nombre_mejor_gmm de la variante con
                          mayor AUC, para usar en comparar_modelos().
    """
    print("\n[Evaluación GMM]")
    informes = {}

    for variante, datos in resultados.items():
        modelo = datos["modelo"]
        X_val = datos["X_val"]
        X_test = datos["X_test"]
        y_true = datos["y_true"]

        # 1. Log-verosimilitud en validación normal y cálculo del umbral
        val_scores = modelo.score_samples(X_val)
        threshold = np.percentile(val_scores, PERCENTILE_THRESHOLD_GMM)

        # 3. Log-verosimilitud en test y detección de anomalías (score < threshold -> 1)
        test_scores = modelo.score_samples(X_test)
        y_pred = (test_scores < threshold).astype(int)

        # 4. Métricas
        acc = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=["Normal", "Anomalía"])

        print(f"\n=== Evaluación GMM [{variante}] (percentil={PERCENTILE_THRESHOLD_GMM}, threshold={threshold:.4f}) ===")
        print(f"Accuracy: {acc:.3f}")
        print("Matriz de confusión:\n", cm)
        print(report)

        # Histograma del score de test (log-verosimilitud) con el umbral
        histograma_error_reconstruccion(test_scores, y_true, threshold, f"Histograma — GMM {variante.capitalize()}",
                                         xlabel='Log-verosimilitud (score_samples)')

        # Matriz de confusión (gráfica)
        matriz_confusion(y_true, y_pred, f"Matriz de confusión — GMM {variante.capitalize()}")

        # Curva ROC / AUC (score continuo = -log-verosimilitud, para que
        # "más alto = más anómalo", igual criterio que autoencoders/IF/CNN regresión)
        fpr, tpr, roc_auc_variante = curva_roc_y_AUC(y_true, -test_scores, f"Curva ROC — GMM {variante.capitalize()}")

        informes[variante] = {
            "threshold": threshold,
            "val_scores": val_scores,
            "test_scores": test_scores,
            "y_true": y_true,
            "y_pred": y_pred,
            "confusion_matrix": cm,
            "classification_report": report,
            "accuracy": acc,
            "fpr": fpr,
            "tpr": tpr,
            "auc": roc_auc_variante,
        }

    # Mejor variante (mayor AUC), la que se usará como "el GMM" en la
    # comparación final de todos los modelos (opción 10 del menú) —
    # mismo criterio que evaluar_autoencoders().
    titulos_gmm = {"light": "GMM — Solo Light", "dark": "GMM — Solo Dark", "combined": "GMM — Light + Dark"}
    mejor_variante = max(informes, key=lambda k: informes[k]["auc"])
    r_mejor = informes[mejor_variante]
    print(f"\nMejor variante de GMM: {titulos_gmm[mejor_variante]} (AUC={r_mejor['auc']:.3f})")

    return {
        "roc_auc_gmm":      r_mejor["auc"],
        "fpr_gmm":          r_mejor["fpr"],
        "tpr_gmm":          r_mejor["tpr"],
        "nombre_mejor_gmm": titulos_gmm[mejor_variante],
    }

def entrenar_isolation_forest(X_light):
    """
    OBJ: Entrenar Isolation Forest sobre las trazas LIGHT normalizadas (sin
         extracción de características). Reserva un 20% de Light como
         validación (no vista en el ajuste, independiente del test final)
         para calibrar después el umbral de clasificación — Opción B:
         percentil sobre esta validación propia, igual criterio que el GMM
         (ver PERCENTILE_THRESHOLD_GMM).
    PARAMS:
        X_light : (np.ndarray) Pulsos LIGHT crudos de entrenamiento (N, 1200), sin canal.
    RETURNS:
        resultados : (dict) con el modelo entrenado, los parámetros de
                     normalización (mean_if, std_if) y la validación Light
                     ya normalizada (X_light_val_norm), necesarios para
                     evaluar_isolation_forest().
    """
    print("\n[Entrenamiento Isolation Forest]")

    X_light_train, X_light_val = train_test_split(X_light, test_size=0.2, random_state=RANDOM_STATE)

    # Normalización con parámetros del conjunto de entrenamiento LIGHT
    mean_if = np.mean(X_light_train)
    std_if  = np.std(X_light_train)
    X_light_train_norm = (X_light_train - mean_if) / std_if
    X_light_val_norm   = (X_light_val   - mean_if) / std_if

    print(f"Shape light train para IF: {X_light_train_norm.shape}")
    print(f"Shape light val para IF:   {X_light_val_norm.shape}")

    modelo_if = IsolationForest(
        n_estimators  = N_ESTIMATORS,
        max_samples   = 'auto',
        contamination = CONTAMINATION,
        random_state  = RANDOM_STATE,
        n_jobs        = -1
    )
    modelo_if.fit(X_light_train_norm)
    print("Entrenamiento completado.")

    return {
        "modelo": modelo_if,
        "mean_if": mean_if,
        "std_if": std_if,
        "X_light_val_norm": X_light_val_norm,
    }

def evaluar_isolation_forest(resultados, X_light_test, X_dark_test):
    """
    OBJ: Evaluar Isolation Forest sobre el conjunto de test combinado
         (X_light_test + X_dark_test), mismo criterio que el resto de modelos
         del TFG (CNN binaria, GMM, autoencoders, CNN regresión).
    PARAMS:
        resultados : (dict) salida de entrenar_isolation_forest().
        X_light_test, X_dark_test : (np.ndarray) Pulsos LIGHT y DARK de test, sin canal.
    RETURNS:
        resultados_if : (dict) modelo, roc_auc_if, fpr_if, tpr_if, scores_light, scores_dark.
    """
    print("\n[Evaluación Isolation Forest]")

    modelo_if = resultados["modelo"]
    mean_if   = resultados["mean_if"]
    std_if    = resultados["std_if"]
    X_light_val_norm = resultados["X_light_val_norm"]

    X_light_val_if_norm = (X_light_test - mean_if) / std_if
    X_dark_if_norm       = (X_dark_test  - mean_if) / std_if

    print(f"Shape light test para IF: {X_light_val_if_norm.shape}")
    print(f"Shape dark test para IF:  {X_dark_if_norm.shape}")

    # score_samples: valores más negativos = más anómalos (evaluado sobre
    # el conjunto de test, no visto en el entrenamiento)
    scores_light = modelo_if.score_samples(X_light_val_if_norm)
    scores_dark  = modelo_if.score_samples(X_dark_if_norm)

    print(f"Score medio light: {np.mean(scores_light):.4f} ± {np.std(scores_light):.4f}")
    print(f"Score medio dark:  {np.mean(scores_dark):.4f} ± {np.std(scores_dark):.4f}")

    # Etiquetas reales: Dark = anomalía = 1, Light = normal = 0
    labels_all = np.concatenate([
        np.zeros(len(scores_light)),
        np.ones(len(scores_dark))
    ])

    # Detección de anomalías (Opción B): percentil bajo del score_samples sobre
    # la validación Light propia (no vista en el ajuste, independiente del
    # test), igual criterio que PERCENTILE_THRESHOLD_GMM. score_samples bajo =
    # camino corto = anomalía.
    val_scores = modelo_if.score_samples(X_light_val_norm)
    threshold_if = np.percentile(val_scores, PERCENTILE_THRESHOLD_IF)
    print(f"Umbral (percentil={PERCENTILE_THRESHOLD_IF} de la validación Light): {threshold_if:.4f}")

    scores_concat = np.concatenate([scores_light, scores_dark])
    y_pred = (scores_concat < threshold_if).astype(int)

    acc_if = accuracy_score(labels_all, y_pred)
    report_if = classification_report(labels_all, y_pred, target_names=["Normal", "Anomalía"])
    print(f"Accuracy (umbral por percentil de validación): {acc_if:.3f}")
    print(report_if)

    # Distribución de scores, con la línea del umbral (score_samples sin negar:
    # a la izquierda del umbral = anomalía, camino corto; a la derecha = normal, camino largo)
    plt.figure(figsize=(8, 4))
    plt.hist(scores_light, bins=40, alpha=0.6, color='orange', density=True, label='Light')
    plt.hist(scores_dark,  bins=40, alpha=0.6, color='black',  density=True, label='Dark')
    plt.axvline(threshold_if, color='red', linestyle='--', label=f'Threshold ({threshold_if:.3f})')
    plt.xlabel('Score de anomalía (score_samples — más bajo = camino más corto = más anómalo)')
    plt.ylabel('Densidad')
    plt.title('Distribución del score de anomalía — Isolation Forest')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    #guardar_figura("isolation_forest_distribucion_score")
    plt.show()

    # Matriz de confusión (gráfica)
    matriz_confusion(labels_all, y_pred, "Matriz de confusión — Isolation Forest")

    # ROC: aquí SÍ se niega el score (-scores_concat), pero solo porque roc_curve()
    # asume "score alto = clase positiva (anomalía)" — es una exigencia de esa
    # función, no de la lógica de clasificación en sí (que usa el score sin negar).
    scores_all = -scores_concat

    fpr_if, tpr_if, _ = roc_curve(labels_all, scores_all)
    roc_auc_if = auc(fpr_if, tpr_if)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr_if, tpr_if, color='darkgreen', linewidth=2, label=f'Isolation Forest (AUC={roc_auc_if:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
    plt.xlabel('Tasa de falsos positivos')
    plt.ylabel('Tasa de verdaderos positivos')
    plt.title('Curva ROC — Isolation Forest')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    #guardar_figura("isolation_forest_roc")
    plt.show()

    print(f"Isolation Forest AUC: {roc_auc_if:.4f}")

    # ── Scatter plot PCA del espacio de trazas ────────────────────────────────
    # A diferencia del GMM, aquí el PCA opera sobre las trazas directamente,
    # no sobre un vector de características extraídas manualmente.

    pca = PCA(n_components=2)
    X_all_2d = pca.fit_transform(np.vstack([X_light_val_if_norm, X_dark_if_norm]))
    varianza = pca.explained_variance_ratio_

    # Score de anomalía como color continuo para los dark
    scores_dark_color = -scores_dark  # más alto = más anómalo

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel izquierdo: coloreado por clase
    axes[0].scatter(X_all_2d[:len(X_light_val_if_norm), 0],
                    X_all_2d[:len(X_light_val_if_norm), 1],
                    c='orange', alpha=0.5, s=12, label='Light', zorder=3)
    axes[0].scatter(X_all_2d[len(X_light_val_if_norm):, 0],
                    X_all_2d[len(X_light_val_if_norm):, 1],
                    c='black', alpha=0.5, s=12, label='Dark', zorder=3)
    axes[0].set_xlabel(f'PC1 ({varianza[0]*100:.1f}%)')
    axes[0].set_ylabel(f'PC2 ({varianza[1]*100:.1f}%)')
    axes[0].set_title('PCA — Coloreado por clase')
    axes[0].legend()
    axes[0].grid(True, linewidth=0.4)

    # Panel derecho: coloreado por score de anomalía (solo dark)
    sc = axes[1].scatter(
        X_all_2d[len(X_light_val_if_norm):, 0],
        X_all_2d[len(X_light_val_if_norm):, 1],
        c=scores_dark_color, cmap='RdYlGn_r',
        alpha=0.7, s=15, zorder=3
    )
    axes[1].scatter(X_all_2d[:len(X_light_val_if_norm), 0],
                    X_all_2d[:len(X_light_val_if_norm), 1],
                    c='orange', alpha=0.3, s=8, label='Light', zorder=2)
    plt.colorbar(sc, ax=axes[1], label='Score de anomalía')
    axes[1].set_xlabel(f'PC1 ({varianza[0]*100:.1f}%)')
    axes[1].set_ylabel(f'PC2 ({varianza[1]*100:.1f}%)')
    axes[1].set_title('PCA — Score de anomalía (dark)')
    axes[1].legend()
    axes[1].grid(True, linewidth=0.4)

    plt.suptitle('Isolation Forest — Espacio de trazas (PCA 2D)', y=1.01)
    plt.tight_layout()
    #guardar_figura("isolation_forest_pca_espacio_trazas")
    plt.show()

    resultados_if = {
        "modelo": modelo_if,
        "roc_auc_if": roc_auc_if,
        "fpr_if": fpr_if,
        "tpr_if": tpr_if,
        "scores_light": scores_light,
        "scores_dark": scores_dark,
        "threshold_if": threshold_if,
        "y_pred": y_pred,
        "accuracy": acc_if,
        "classification_report": report_if,
    }

    return resultados_if

def fpr_en_tpr(fpr, tpr, tpr_objetivo):
    """
    OBJ: Interpola la curva ROC para obtener la tasa de falsos positivos
         (FPR) correspondiente a una tasa de verdaderos positivos (TPR)
         objetivo fija (punto de operación).
    PARAMS:
        fpr, tpr : (np.ndarray) Puntos de la curva ROC (salida de roc_curve).
        tpr_objetivo : (float) TPR deseado (p.ej. 0.95).
    RETURNS:
        (float) FPR interpolado en ese punto de operación.
    """
    return float(np.interp(tpr_objetivo, tpr, fpr))

def tabla_operacion_modelos(modelos, tprs_objetivo=(0.95, 0.99)):
    """
    OBJ: Complementa el AUC (métrica agregada) con la FPR a puntos de
         operación fijos (TPR=0.95 y TPR=0.99 por defecto): dado que se
         exige detectar ese porcentaje de pulsos DARK, qué fracción de
         pulsos LIGHT se rechaza por error.
    PARAMS:
        modelos : (list) de tuplas (nombre, fpr, tpr, auc), una por modelo.
        tprs_objetivo : (tuple) TPR fijos a evaluar.
    RETURNS:
        filas : (list) de dicts con los valores de la tabla (auc y FPR a
                 cada TPR objetivo), por si se quieren reutilizar luego
                 en la memoria.
    """
    print("\n" + "=" * 72)
    print(" TABLA DE PUNTOS DE OPERACIÓN (FPR a TPR fijo)")
    print("=" * 72)

    cabecera = f"{'Modelo':<28}{'AUC':>8}" + "".join(
        f"{'FPR@TPR=' + str(t):>16}" for t in tprs_objetivo
    )
    print(cabecera)
    print("-" * len(cabecera))

    filas = []
    for nombre, fpr, tpr, roc_auc in modelos:
        fila = {"modelo": nombre, "auc": roc_auc}
        linea = f"{nombre:<28}{roc_auc:>8.3f}"
        for t in tprs_objetivo:
            fpr_t = fpr_en_tpr(fpr, tpr, t)
            fila[f"fpr_tpr_{t}"] = fpr_t
            linea += f"{fpr_t:>16.3f}"
        print(linea)
        filas.append(fila)

    print("=" * 72)
    print("Lectura: FPR@TPR=0.95 = proporción de pulsos LIGHT rechazados por")
    print("error al exigir detectar el 95% de los pulsos DARK (análogo para")
    print("0.99). Cuanto más bajo, mejor.")

    return filas

def comparar_modelos(roc_auc_cnn, fpr_cnn, tpr_cnn,
                      roc_auc_ae, fpr_ae, tpr_ae,
                      roc_auc_gmm, fpr_gmm, tpr_gmm,
                      roc_auc_if, fpr_if, tpr_if,
                      roc_auc_reg, fpr_reg, tpr_reg,
                      nombre_gmm='GMM', nombre_ae='Autoencoder'):
    """
    OBJ: Visualizar las curvas ROC de todos los modelos entrenados, para
         comparar su capacidad de discriminación Light/Dark. Del
         autoencoder y del GMM (cada uno con varias variantes) solo se
         pinta la mejor variante (mayor AUC) de cada uno, para no saturar
         la gráfica final con curvas ya comparadas en sus propios
         apartados (Secciones de evaluación de Autoencoders y GMM).
    PARAMS:
        roc_auc_cnn, fpr_cnn, tpr_cnn : salida de evaluar_cnn().
        roc_auc_ae, fpr_ae, tpr_ae : salida de evaluar_autoencoders() (ya es la mejor variante).
        roc_auc_gmm, fpr_gmm, tpr_gmm : salida de evaluar_gmm() (ya es la mejor variante).
        roc_auc_if, fpr_if, tpr_if : salida de evaluar_isolation_forest().
        roc_auc_reg, fpr_reg, tpr_reg: salida de entrenar_CNN_regresion
        nombre_gmm : (str) nombre de la variante de GMM representada (p.ej. "GMM — Solo Dark").
        nombre_ae : (str) nombre de la variante de Autoencoder representada (p.ej. "Autoencoder Solo Light").
    """
    print("\n[Comparación de modelos]")

    plt.figure(figsize=(8, 7))

    # Se recopila (nombre, fpr, tpr, auc) de cada curva dibujada, para
    # reutilizarlo después en la tabla de puntos de operación.
    modelos_roc = []

    # CNN binaria
    plt.plot(fpr_cnn, tpr_cnn, color='steelblue', linewidth=2,
              label=f'CNN Binaria (AUC={roc_auc_cnn:.3f})')
    modelos_roc.append(('CNN Binaria', fpr_cnn, tpr_cnn, roc_auc_cnn))

    # Isolation Forest
    plt.plot(fpr_if, tpr_if, color='darkgreen', linewidth=2,
              label=f'Isolation Forest (AUC={roc_auc_if:.3f})')
    modelos_roc.append(('Isolation Forest', fpr_if, tpr_if, roc_auc_if))

    # GMM (mejor variante)
    plt.plot(fpr_gmm, tpr_gmm, color='purple', linewidth=2,
              label=f'{nombre_gmm} (AUC={roc_auc_gmm:.3f})')
    modelos_roc.append((nombre_gmm, fpr_gmm, tpr_gmm, roc_auc_gmm))

    #CNN Regresion
    plt.plot(fpr_reg, tpr_reg, color='crimson', linewidth=2,
          label=f'CNN Regresión (AUC={roc_auc_reg:.3f})')
    modelos_roc.append(('CNN Regresión', fpr_reg, tpr_reg, roc_auc_reg))

    # Autoencoder (mejor variante, ya elegida en evaluar_autoencoders())
    plt.plot(fpr_ae, tpr_ae, color='orange', linewidth=2,
              label=f'{nombre_ae} (AUC={roc_auc_ae:.3f})')
    modelos_roc.append((nombre_ae, fpr_ae, tpr_ae, roc_auc_ae))

    plt.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Clasificador aleatorio')
    plt.xlabel('Tasa de falsos positivos')
    plt.ylabel('Tasa de verdaderos positivos')
    plt.title('Curvas ROC — Comparación de todos los modelos')
    plt.legend(loc='lower right')
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    #guardar_figura("roc_comparacion_completa")
    plt.show()

    tabla_operacion_modelos(modelos_roc)

    print("Comparación completada.")

# ==================================================
# ============ BLOQUE CNN DE REGRESION =============
# ==================================================
def build_cnn_regresion(input_shape, num_conv_layers, num_filters,
                        kernel_size, dense_initial_units,
                        num_dense_layers, dropout_rate, learning_rate):
    """
    OBJ: Construye la arquitectura de la CNN de regresión.
        Misma estructura convolucional que la CNN binaria; cambia
        la salida (sigmoid) y función de pérdida (MAE).
    PARAMS:
        input_shape : (tuple) Forma de entrada, p.ej. (1200, 1).
        num_conv_layers, num_filters, kernel_size : (int) Hiperparámetros conv.
        dense_initial_units, num_dense_layers, dropout_rate : (int/float) Hiperparámetros densos.
        learning_rate : (float) Tasa de aprendizaje del optimizador Adam.
    RETURNS:
        model : (tf.keras.Model) Modelo compilado, sin entrenar.
    """
    model = models.Sequential()
    initializer = initializers.GlorotUniform()

    for i in range(num_conv_layers):
        if i == 0:
            model.add(layers.Conv1D(
                filters=num_filters, kernel_size=kernel_size,
                activation='tanh', kernel_initializer=initializer,
                input_shape=input_shape
            ))
        else:
            model.add(layers.Conv1D(
                filters=num_filters, kernel_size=kernel_size,
                activation='tanh', kernel_initializer=initializer
            ))
        model.add(layers.MaxPooling1D(pool_size=2))

    model.add(layers.Flatten())

    units = dense_initial_units
    for _ in range(num_dense_layers):
        model.add(layers.Dense(units, activation='relu', kernel_initializer=initializer))
        model.add(layers.Dropout(dropout_rate))
        units = units // 2

    # Salida de regresión: 1 neurona, activación lineal
    model.add(layers.Dense(1, activation='linear', name='output_regresion'))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mae',
        metrics=['mae']
    )

    return model

def preparar_datos_cnn_regresion(X_light, X_dark, test_size_val=0.2, random_state=42):
    """
    OBJ: Calcular el target (V_min), normalizar trazas y target (con
         parámetros calculados solo a partir de light). Split
         train/val (solo light, mismo criterio que el autoencoder).
    PARAMS:
        X_light, X_dark : (np.ndarray) Pulsos crudos (N, 1200), en V, offset eliminado.
        test_size_val : (float) Porcentaje de validación.
        random_state : (int) Semilla.
    RETURNS:
        X_l_train, X_l_val, y_l_train, y_l_val : conjuntos de entrenamiento/validación (solo light).
        X_light_norm, X_dark_norm : (np.ndarray) trazas normalizadas con canal, (N, 1200, 1).
        y_light_norm, y_dark_norm : (np.ndarray) targets normalizados, (N,).
        mean_reg, std_reg, mean_y, std_y : (float) parámetros de normalización (para desnormalizar luego si hace falta).
    """
    # Target: V_min de cada traza (proporcional a la energía)
    y_light_reg = np.min(X_light, axis=1)
    y_dark_reg  = np.min(X_dark,  axis=1)

    print(f"Rango V_min light: {y_light_reg.min():.4f} a {y_light_reg.max():.4f} V")
    print(f"Rango V_min dark:  {y_dark_reg.min():.4f} a {y_dark_reg.max():.4f} V")

    plt.figure(figsize=(8, 4))
    plt.hist(y_light_reg * 1000, bins=40, alpha=0.6, color='orange', density=True, label='Light')
    plt.hist(y_dark_reg  * 1000, bins=40, alpha=0.6, color='black',  density=True, label='Dark')
    plt.xlabel('V_min (mV)')
    plt.ylabel('Densidad')
    plt.title('Distribución del target de regresión por clase')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    plt.show()

    #Normalización de las trazas (entrada), con parámetros de light
    mean_reg = np.mean(X_light)
    std_reg  = np.std(X_light)

    X_light_norm = ((X_light - mean_reg) / std_reg)[..., np.newaxis]
    X_dark_norm  = ((X_dark  - mean_reg) / std_reg)[..., np.newaxis]

    #Normalización del target (salida), con parámetros de light
    mean_y = np.mean(y_light_reg)
    std_y  = np.std(y_light_reg)

    y_light_norm = (y_light_reg - mean_y) / std_y
    y_dark_norm  = (y_dark_reg  - mean_y) / std_y

    # Split train/val solo con light
    X_l_train, X_l_val, y_l_train, y_l_val = train_test_split(X_light_norm, y_light_norm,
        test_size=test_size_val, random_state=random_state)

    print(f"Train: {X_l_train.shape} | Val: {X_l_val.shape}")

    return (X_l_train, X_l_val, y_l_train, y_l_val,
            X_light_norm, X_dark_norm, y_light_norm, y_dark_norm,
            mean_reg, std_reg, mean_y, std_y)

def entrenar_cnn_regresion(X_light, X_dark):
    """
    OBJ: entrenar la CNN de regresión.
    PARAMS:
        X_light, X_dark : (np.ndarray) Pulsos crudos de entrenamiento (N, 1200).
    RETURNS:
        resultados : (dict) modelo, history y todo lo necesario para evaluar después.
    """
    print("\n[Entrenamiento CNN Regresión]")

    (X_l_train, X_l_val, y_l_train, y_l_val,
     X_light_norm, X_dark_norm, y_light_norm, y_dark_norm,
     mean_reg, std_reg, mean_y, std_y) = preparar_datos_cnn_regresion(X_light, X_dark)

    cnn_reg = build_cnn_regresion(
        input_shape         = X_l_train.shape[1:],
        num_conv_layers     = CNN_NUM_CONV_LAYERS,
        num_filters         = CNN_NUM_FILTERS,
        kernel_size         = CNN_KERNEL_SIZE,
        dense_initial_units = CNN_DENSE_INITIAL_UNITS,
        num_dense_layers    = CNN_NUM_DENSE_LAYERS,
        dropout_rate        = CNN_DROPOUT_RATE,
        learning_rate       = CNN_LEARNING_RATE
    )
    cnn_reg.summary()

    history_reg = cnn_reg.fit(
        X_l_train, y_l_train,
        validation_data=(X_l_val, y_l_val),
        epochs=EPOCHS,
        batch_size=CNN_BATCH_SIZE,
        shuffle=True
    )

    print("Entrenamiento de la CNN de regresión completado.")

    return {
        "modelo": cnn_reg,
        "history": history_reg,
        "X_light_norm": X_light_norm,
        "X_dark_norm": X_dark_norm,
        "y_light_norm": y_light_norm,
        "y_dark_norm": y_dark_norm,
        "mean_y": mean_y,
        "std_y": std_y
    }

def evaluar_cnn_regresion(resultados_reg):
    """
    OBJ: Evaluar la CNN de regresión: curva de aprendizaje, distribución
         del error de predicción por clase, scatter V_min real vs predicho
         y curva ROC (usando el error de predicción como score de anomalía).
    PARAMS:
        resultados_reg : (dict) salida de entrenar_cnn_regresion().
    RETURNS:
        err_reg_light, err_reg_dark : (np.ndarray) errores de predicción por clase.
        roc_auc_reg : (float) AUC de la curva ROC.
        fpr_reg, tpr_reg : (np.ndarray) puntos de la curva ROC.
    """
    print("\n[Evaluación CNN Regresión]")

    cnn_reg      = resultados_reg["modelo"]
    history_reg  = resultados_reg["history"]
    X_light_norm = resultados_reg["X_light_norm"]
    X_dark_norm  = resultados_reg["X_dark_norm"]
    y_light_norm = resultados_reg["y_light_norm"]
    y_dark_norm  = resultados_reg["y_dark_norm"]

    # Curva de aprendizaje
    plt.figure(figsize=(7, 4))
    plt.plot(history_reg.history['loss'],     color='steelblue', label='Train MAE')
    plt.plot(history_reg.history['val_loss'], color='steelblue', linestyle='--', label='Val MAE')
    plt.xlabel('Epoca')
    plt.ylabel('MAE')
    plt.title('Curva de aprendizaje — CNN Regresión')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    #guardar_figura("cnn_regresion_curva_aprendizaje")
    plt.show()

    # Error de predicción por pulso (score de anomalía)
    y_pred_light = cnn_reg.predict(X_light_norm, verbose=0).flatten()
    y_pred_dark  = cnn_reg.predict(X_dark_norm,  verbose=0).flatten()

    err_reg_light = np.abs(y_light_norm - y_pred_light)
    err_reg_dark  = np.abs(y_dark_norm  - y_pred_dark)

    # Distribución del error
    plt.figure(figsize=(8, 4))
    plt.hist(err_reg_light, bins=40, alpha=0.6, color='orange', density=True, label='Light')
    plt.hist(err_reg_dark,  bins=40, alpha=0.6, color='black',  density=True, label='Dark')
    plt.xlabel('Error de predicción de V_min (unidades normalizadas)')
    plt.ylabel('Densidad')
    plt.title('Distribución del error de predicción — CNN Regresión')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    #guardar_figura("cnn_regresion_distribucion_error")
    plt.show()

    # Scatter V_min real vs predicho
    plt.figure(figsize=(7, 6))
    plt.scatter(y_light_norm, y_pred_light, c='orange', alpha=0.4, s=10, label='Light')
    plt.scatter(y_dark_norm,  y_pred_dark,  c='black',  alpha=0.4, s=10, label='Dark')
    plt.plot([-3, 3], [-3, 3], 'r--', linewidth=1, label='Predicción perfecta')
    plt.xlabel('V_min real (normalizado)')
    plt.ylabel('V_min predicho (normalizado)')
    plt.title('V_min real vs predicho — CNN Regresión')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    #guardar_figura("cnn_regresion_scatter_real_vs_predicho")
    plt.show()

    # Curva ROC: error de predicción como score de anomalía
    scores_all = np.concatenate([err_reg_light, err_reg_dark])
    labels_all = np.concatenate([
        np.zeros(len(err_reg_light)),  # light = normal = 0
        np.ones(len(err_reg_dark))     # dark  = anomalía = 1
    ])

    fpr_reg, tpr_reg, _ = roc_curve(labels_all, scores_all)
    roc_auc_reg = auc(fpr_reg, tpr_reg)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr_reg, tpr_reg, color='crimson', linewidth=2,
              label=f'CNN Regresión (AUC={roc_auc_reg:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
    plt.xlabel('Tasa de falsos positivos')
    plt.ylabel('Tasa de verdaderos positivos')
    plt.title('Curva ROC — CNN Regresión')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    #guardar_figura("cnn_regresion_roc")
    plt.show()

    print(f"CNN Regresión AUC: {roc_auc_reg:.4f}")

    return err_reg_light, err_reg_dark, roc_auc_reg, fpr_reg, tpr_reg

# ================= BLOQUE MAIN ===============
main()