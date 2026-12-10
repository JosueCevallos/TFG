"""Comparación final de todos los modelos (curvas ROC y tabla de puntos de operación)."""

import matplotlib.pyplot as plt
from datos import guardar_figura
from evaluacion_comun import tabla_operacion_modelos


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
    guardar_figura("roc_comparacion_completa")
    plt.show()

    tabla_operacion_modelos(modelos_roc)

    print("Comparación completada.")

