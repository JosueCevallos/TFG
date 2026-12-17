"""Funciones de evaluación compartidas por GMM, Autoencoders, Isolation Forest y CNN de regresión."""

from sklearn.metrics import auc
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns
from datos import guardar_figura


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

def histograma_error_reconstruccion(err_reconstruccion_test, y_test, threshold, title, xlabel='Error de reconstrucción (MAE)', log_x=False):
    """
    OBJ: Representa el histograma del score de test (error de reconstrucción,
         log-verosimilitud, etc.) separado por clase real, con el umbral marcado.
    PARAMS:
        err_reconstruccion_test : (np.ndarray) Score sobre el conjunto de test.
        y_test : (np.ndarray) Etiquetas verdaderas del conjunto de test.
        threshold : (float) Umbral para la detección de anomalías.
        title : (str) Título de la gráfica.
        xlabel : (str) Etiqueta del eje X (depende de qué score se esté representando).
        log_x : (bool) Si True, usa bins espaciados logarítmicamente y eje X
                 en escala log — solo válido si el score es siempre > 0
                 (en GMM, puede ser negativa).
    RETURNS:
        None
    """
    if log_x:
        positivos = err_reconstruccion_test[err_reconstruccion_test > 0]
        # Percentil 1 en vez del mínimo real: evita que un puñado de valores casi
        # nulos estiren el eje hacia la izquierda y dejen varias décadas vacías.
        lo = np.percentile(positivos, 1)
        hi = positivos.max()
        bins = np.logspace(np.log10(lo), np.log10(hi), 30)
    else:
        bins = 30

    plt.figure(figsize=(7, 6))
    plt.hist(err_reconstruccion_test[y_test == 0], bins=bins, alpha=0.5, label='Normal', color='orange')
    plt.hist(err_reconstruccion_test[y_test == 1], bins=bins, alpha=0.5, label='Anomalía', color='steelblue')
    plt.axvline(threshold, color='red', linestyle='--', label=f'Threshold ({threshold:.3f})')
    if log_x:
        plt.xscale('log')
        ax = plt.gca()
        # Más marcas en el eje X: una por década (1, 10, 100...) y marcas intermedias
        # (2, 3, 5, 7...), con formato decimal.
        ax.xaxis.set_major_locator(ticker.LogLocator(base=10))
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.xaxis.set_minor_locator(ticker.LogLocator(base=10, subs=(2, 3, 5, 7)))
        ax.xaxis.set_minor_formatter(ticker.ScalarFormatter())
        ax.tick_params(axis='x', which='minor', labelsize=8)
        plt.setp(ax.xaxis.get_minorticklabels(), rotation=45)
    plt.xlabel(xlabel)
    plt.ylabel('Frecuencia')
    plt.title(title)
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    guardar_figura(f"{title.replace(' ', '_').lower()}_histograma_error_reconstruccion")
    plt.show()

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
