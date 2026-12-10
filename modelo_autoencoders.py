"""Autoencoders (Solo Light, Solo Dark, Light+Dark) para detección de anomalías por error de reconstrucción."""

from keras import Input
from keras.models import Model
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import keras.layers as layers
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import tensorflow as tf
from config import BATCH_SIZE, EPOCHS, LATENT_DIM, PERCENTILE_THRESHOLD
from datos import guardar_figura
from evaluacion_comun import curva_roc_y_AUC, histograma_error_reconstruccion, matriz_confusion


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

    # Mejor variante (mayor AUC), la que se usará en
    # la comparación final de todos los modelos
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
        print(f"\nInforme de clasificación para Autoencoder {variante.capitalize()}:")
        print(classification_report(y_test, y_pred, target_names=["Normal", "Anomalía"]))
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy:.3f}")
        # Histograma de errores de reconstruccion sobre X_test
        histograma_error_reconstruccion(err_reconstruccion_test, y_test, thresholds[variante], f"Histograma — Autoencoder {variante.capitalize()}")
        matriz_confusion(y_test, y_pred, f"Matriz de confusión — Autoencoder {variante.capitalize()}")
        titulo_variante = f"Autoencoder {variante.capitalize()}"
        fpr, tpr, roc_auc_variante = curva_roc_y_AUC(y_test, err_reconstruccion_test, f"Curva ROC — {titulo_variante}")
        resultados_roc[variante] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc_variante, "titulo": titulo_variante}

    return resultados_roc


def visualizar_scatterplots_autoencoders(resultados):
    """
    OBJ: Dibuja el espacio latente de los tres autoencoders sobre su
         propio X_test (ya normalizado) e y_test.
    PARAMS:
        resultados : (dict) salida de entrenar_autoencoders().
    """

    config_variantes = [
        ("light", "Espacio latente — Entrenado con Light", "scatter_latente_light"),
        ("dark", "Espacio latente — Entrenado con Dark", "scatter_latente_dark"),
        ("combined", "Espacio latente — Entrenado con Light + Dark", "scatter_latente_combinado"),
    ]

    for variante, titulo, nombre_archivo in config_variantes:
        X_test = resultados[variante]["X_test"]
        y_test = resultados[variante]["y_test"]
        scatter_latente(
            resultados[variante]["encoder"],
            X_test,
            y_test,
            titulo,
            nombre_archivo
        )


def scatter_latente(encoder, X_test, y_test, titulo, nombre_archivo):
    z_test = encoder.predict(X_test, verbose=0)
    tam = len(z_test) // 2  # mitad de los datos de test (light y dark)
    pca   = PCA(n_components=2)
    z_2d  = pca.fit_transform(z_test)

    varianza = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.scatter(z_2d[:tam, 0], z_2d[:tam, 1],
               c='orange', alpha=0.3, s=12, label='Light', zorder=3)
    ax.scatter(z_2d[tam:, 0], z_2d[tam:, 1],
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
    guardar_figura(nombre_archivo)
    plt.show()

