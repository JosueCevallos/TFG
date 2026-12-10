"""CNN de clasificación binaria (Light/Dark)."""

from sklearn.metrics import auc
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import keras.initializers as initializers
import keras.layers as layers
import keras.models as models
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from config import CNN_BATCH_SIZE, CNN_DENSE_INITIAL_UNITS, CNN_DROPOUT_RATE, CNN_KERNEL_SIZE, CNN_LEARNING_RATE, CNN_NUM_CONV_LAYERS, CNN_NUM_DENSE_LAYERS, CNN_NUM_FILTERS, EPOCHS
from datos import guardar_figura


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

    # Variables dependientes para luego comprobar rendimiento real del modelo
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


def evaluar_cnn(model, history, X_test, y_true):

    plt.plot(history.history['accuracy'], label='training accuracy')
    plt.plot(history.history['val_accuracy'], label = 'val_accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.ylabel('Accuracy')
    plt.ylim([0.5, 1])
    guardar_figura("cnn_binaria_curva_accuracy")
    plt.show()
    print("\n")
    loss, accuracy = model.evaluate(X_test, y_true)

    print(f"Validation accuracy: {accuracy:.4f}")
    print("\n")

    y_proba = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_proba >= 0.5).astype(int)
    print(classification_report(y_true,y_pred,target_names=["Light", "Dark"]))

    cm = confusion_matrix(y_true.astype(int), y_pred)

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
    guardar_figura("cnn_binaria_matriz_confusion")
    plt.show()
    print("\n")
    # ROC (y_proba ya es P(Dark=1=anomalía), igual que y_true)
    fpr_cnn, tpr_cnn, thresholds = roc_curve(
        y_true,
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
    guardar_figura("cnn_binaria_roc")
    plt.show()

    return y_proba, y_pred, roc_auc_cnn, fpr_cnn, tpr_cnn

