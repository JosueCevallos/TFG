"""CNN de regresión (predicción de V_min) para detección de anomalías por error de predicción."""

from sklearn.metrics import accuracy_score
from sklearn.metrics import auc
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
import keras.initializers as initializers
import keras.layers as layers
import keras.models as models
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from config import CNN_BATCH_SIZE, CNN_DENSE_INITIAL_UNITS, CNN_DROPOUT_RATE, CNN_KERNEL_SIZE, CNN_LEARNING_RATE, CNN_NUM_CONV_LAYERS, CNN_NUM_DENSE_LAYERS, CNN_NUM_FILTERS, EPOCHS, PERCENTILE_THRESHOLD_REG
from datos import guardar_figura
from evaluacion_comun import matriz_confusion


def build_cnn_regresion(input_shape):
    """
    OBJ: Construye la arquitectura de la CNN de regresión.
        Misma estructura convolucional que la CNN binaria (usa los mismos
        hiperparámetros globales CNN_*); cambia la salida (lineal) y la
        función de pérdida (MAE).
    PARAMS:
        input_shape : (tuple) Forma de entrada (N, 1200, 1) para la CNN de regresión.
    RETURNS:
        model : (tf.keras.Model) Modelo compilado, sin entrenar.
    """
    model = models.Sequential()
    initializer = initializers.GlorotUniform()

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

    units = CNN_DENSE_INITIAL_UNITS
    for _ in range(CNN_NUM_DENSE_LAYERS):
        model.add(layers.Dense(units, activation='relu', kernel_initializer=initializer))
        model.add(layers.Dropout(CNN_DROPOUT_RATE))
        units = units // 2

    # Salida de regresión: 1 neurona, activación lineal
    model.add(layers.Dense(1, activation='linear', name='output_regresion'))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CNN_LEARNING_RATE),
        loss='mae',
        metrics=['mae']
    )

    return model


def preparar_datos_cnn_regresion(X_light):
    """
    OBJ: Calcular el target (V_min) y preparar train/val para la CNN de
         regresión. Solo usa Light (es el único conjunto con el que se
         entrena). División train/val ANTES de normalizar, para que el
         scaler no vea nunca los datos de validación.
    PARAMS:
        X_light : (np.ndarray) Pulsos LIGHT crudos de entrenamiento (N, 1200), en V, offset eliminado.
    RETURNS:
        X_l_train, X_l_val, y_l_train, y_l_val : conjuntos normalizados de train/val.
        mean, std, mean_y, std_y : (float) parámetros de normalización
                     (entrada y target), calculados SOLO con train — necesarios
                     para evaluar_cnn_regresion().
    """
    # Target: V_min de cada traza (proporcional a la energía)
    y_Vmin = np.min(X_light, axis=1)

    # División train/val ANTES de normalizar (sobre datos crudos)
    X_train_raw, X_val_raw, y_train_raw, y_val_raw = train_test_split(
        X_light, y_Vmin, test_size=0.2, random_state=42)

    # Normalización: SOLO con estadísticas de train (entrada y target)
    mean_X, std_X = np.mean(X_train_raw), np.std(X_train_raw)
    mean_y,   std_y   = np.mean(y_train_raw), np.std(y_train_raw)

    X_train_norm = ((X_train_raw - mean_X) / std_X)[..., np.newaxis]
    X_val_norm   = ((X_val_raw   - mean_X) / std_X)[..., np.newaxis]
    y_train_norm = (y_train_raw - mean_y) / std_y
    y_val_norm   = (y_val_raw   - mean_y) / std_y

    print(f"Train: {X_train_norm.shape} | Val: {X_val_norm.shape}")

    return X_train_norm, X_val_norm, y_train_norm, y_val_norm, mean_X, std_X, mean_y, std_y


def entrenar_cnn_regresion(X_light):
    """
    OBJ: entrenar la CNN de regresión. Solo se entrena con pulsos LIGHT.
    PARAMS:
        X_light : (np.ndarray) Pulsos LIGHT crudos de entrenamiento (N, 1200).
    RETURNS:
        resultados : (dict) modelo, history y parámetros de normalización,
                     necesarios para evaluar_cnn_regresion().
    """
    print("\n[Entrenamiento CNN Regresión]")

    X_train, X_val, y_train, y_val, mean_X, std_X, mean_y, std_y = preparar_datos_cnn_regresion(X_light)
    #y_train e y_val son V_min normalizados del conjunto de train y val
    cnn_reg = build_cnn_regresion(input_shape=X_train.shape[1:])
    cnn_reg.summary()

    history_reg = cnn_reg.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=CNN_BATCH_SIZE,
        shuffle=True
    )

    print("Entrenamiento de la CNN de regresión completado.")

    # Error de predicción sobre la validación Light propia (no vista en el
    # ajuste), para calibrar después el umbral de 
    y_pred_val = cnn_reg.predict(X_val, verbose=0).flatten()
    err_val = np.abs(y_val - y_pred_val)

    return {
        "modelo": cnn_reg,
        "history": history_reg,
        "mean_X": mean_X,
        "std_X": std_X,
        "mean_y": mean_y,
        "std_y": std_y,
        "err_val": err_val,
    }


def evaluar_cnn_regresion(resultados_reg, X_light_test, X_dark_test):
    """
    OBJ: Evaluar la CNN de regresión sobre el conjunto de test combinado
         (X_light_test + X_dark_test), no visto ni en el entrenamiento ni
         en la validación: curva de aprendizaje, distribución del target
         real por clase, detección de anomalías (umbral por percentil),
         distribución del error de predicción y curva ROC (error de
         predicción como score de anomalía).
    PARAMS:
        resultados_reg : (dict) salida de entrenar_cnn_regresion().
        X_light_test, X_dark_test : (np.ndarray) Pulsos LIGHT y DARK de test, sin canal.
    RETURNS:
        resultados_reg_eval : (dict) err_reg_light, err_reg_dark, roc_auc_reg,
                     fpr_reg, tpr_reg, threshold_reg, y_pred, accuracy,
                     classification_report.
    """
    print("\n[Evaluación CNN Regresión]")

    cnn_reg     = resultados_reg["modelo"]
    history_reg = resultados_reg["history"]
    mean_X, std_X = resultados_reg["mean_X"], resultados_reg["std_X"]
    mean_y,   std_y   = resultados_reg["mean_y"],   resultados_reg["std_y"]

    # Target real (V_min) del conjunto de test
    y_light_test_real = np.min(X_light_test, axis=1)
    y_dark_test_real  = np.min(X_dark_test,  axis=1)

    print(f"Rango V_min light (test): {y_light_test_real.min():.4f} a {y_light_test_real.max():.4f} V")
    print(f"Rango V_min dark (test):  {y_dark_test_real.min():.4f} a {y_dark_test_real.max():.4f} V")

    plt.figure(figsize=(8, 4))
    plt.hist(y_light_test_real * 1000, bins=40, alpha=0.6, color='orange', density=True, label='Light')
    plt.hist(y_dark_test_real  * 1000, bins=40, alpha=0.6, color='black',  density=True, label='Dark')
    plt.xlabel('V_min (mV)')
    plt.ylabel('Densidad')
    plt.title('Distribución del target de regresión por clase (test)')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    plt.show()

    # Normalización del conjunto de test, con las estadísticas de TRAIN
    X_light_test = ((X_light_test - mean_X) / std_X)[..., np.newaxis]
    X_dark_test  = ((X_dark_test  - mean_X) / std_X)[..., np.newaxis]
    y_light_test_real = (y_light_test_real - mean_y) / std_y
    y_dark_test_real  = (y_dark_test_real  - mean_y) / std_y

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
    guardar_figura("cnn_regresion_curva_aprendizaje")
    plt.show()

    # Error de predicción por pulso (score de anomalía), sobre el test real
    y_pred_light = cnn_reg.predict(X_light_test, verbose=0).flatten()
    y_pred_dark  = cnn_reg.predict(X_dark_test,  verbose=0).flatten()

    err_reg_light = np.abs(y_light_test_real - y_pred_light)
    err_reg_dark  = np.abs(y_dark_test_real  - y_pred_dark)

    # Detección de anomalías: percentil alto del error de predicción sobre la
    # validación Light propia (error alto = anomalía, igual criterio que el autoencoder)
    threshold_reg = np.percentile(resultados_reg["err_val"], PERCENTILE_THRESHOLD_REG)
    print(f"Umbral (percentil={PERCENTILE_THRESHOLD_REG} de la validación Light): {threshold_reg:.4f}")

    scores_all = np.concatenate([err_reg_light, err_reg_dark])
    y_true = np.concatenate([
        np.zeros(len(err_reg_light)),  # light = normal = 0
        np.ones(len(err_reg_dark))     # dark  = anomalía = 1
    ])
    y_pred = (scores_all > threshold_reg).astype(int)

    acc_reg = accuracy_score(y_true, y_pred)
    report_reg = classification_report(y_true, y_pred, target_names=["Normal", "Anomalía"])
    print(f"Accuracy (umbral por percentil de validación): {acc_reg:.3f}")
    print(report_reg)

    # Distribución del error, con la línea del umbral
    plt.figure(figsize=(8, 4))
    plt.hist(err_reg_light, bins=40, alpha=0.6, color='orange', density=True, label='Light')
    plt.hist(err_reg_dark,  bins=40, alpha=0.6, color='black',  density=True, label='Dark')
    plt.axvline(threshold_reg, color='red', linestyle='--', label=f'Threshold ({threshold_reg:.3f})')
    plt.xlabel('Error de predicción de V_min (unidades normalizadas)')
    plt.ylabel('Densidad')
    plt.title('Distribución del error de predicción — CNN Regresión')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    guardar_figura("cnn_regresion_distribucion_error")
    plt.show()

    matriz_confusion(y_true, y_pred, "Matriz de confusión — CNN Regresión")

    # Curva ROC: error de predicción como score de anomalía (reutiliza
    # scores_all/y_true ya calculados para la detección de anomalías)
    fpr_reg, tpr_reg, _ = roc_curve(y_true, scores_all)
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
    guardar_figura("cnn_regresion_roc")
    plt.show()

    print(f"CNN Regresión AUC: {roc_auc_reg:.4f}")

    return {
        "err_reg_light": err_reg_light,
        "err_reg_dark": err_reg_dark,
        "roc_auc_reg": roc_auc_reg,
        "fpr_reg": fpr_reg,
        "tpr_reg": tpr_reg,
        "threshold_reg": threshold_reg,
        "y_pred": y_pred,
        "accuracy": acc_reg,
        "classification_report": report_reg,
    }

