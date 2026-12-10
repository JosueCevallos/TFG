"""Carga de datasets ROOT, estudio exploratorio y preparación de la ventana de muestras."""

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os
import uproot
from config import FIGURAS_DIR


def guardar_figura(nombre):
    """Guardar la figura actual"""
    os.makedirs(FIGURAS_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIGURAS_DIR, f"{nombre}.png"), dpi=150, bbox_inches="tight")

""" BLOQUE MENU PRINCIPAL """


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
    guardar_figura("comparativa_trazas_temporales_light")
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
    guardar_figura("comparativa_primeras_trazas_light")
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
    guardar_figura("comparativa_trazas_dark")
    plt.show()
    
    # ===================================
    # Subplots de Pulsos Medios (con vs sin offset)
    # ===================================
    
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
    guardar_figura("estudio_pulso_medio_ventana")
    plt.show()
    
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
    for traza in LIGHT_PULSES[n_samples:n_samples+2000]: #SOLO PARA TESTING
        trazas_light_test.append(traza[inicio:fin])
    for traza in DARK_PULSES[n_samples:n_samples+2000]: #SOLO PARA TESTING
        trazas_dark_test.append(traza[inicio:fin])

    input_len = fin - inicio
    print(f"Ventana seleccionada: [{inicio}:{fin}]")
    print(f"Longitud de traza resultante: {input_len} muestras "
          f"({input_len / 50:.1f} µs a 50 MHz)")
    
    # ===================================
    # Primeras trazas LIGHT recortadas
    # ===================================

    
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
    guardar_figura("estudio_pulso_medio_ventana")
    return np.array(trazas_light), np.array(trazas_dark), np.array(trazas_light_test), np.array(trazas_dark_test)

