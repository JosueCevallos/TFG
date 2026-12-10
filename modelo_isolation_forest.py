"""Isolation Forest para detección de anomalías."""

from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score
from sklearn.metrics import auc
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
from config import CONTAMINATION, N_ESTIMATORS, PERCENTILE_THRESHOLD_IF, RANDOM_STATE
from datos import guardar_figura
from evaluacion_comun import matriz_confusion


def entrenar_isolation_forest(X_light):
    """
    OBJ: Entrenar Isolation Forest sobre las trazas LIGHT normalizadas (sin
         extracción de características).
    PARAMS:
        X_light : (np.ndarray) Pulsos LIGHT crudos de entrenamiento (N, 1200), sin canal.
    RETURNS:
        resultados : (dict) con el modelo entrenado, los parámetros de
                     normalización (mean_if, std_if) y la validación Light
                     ya normalizada (X_val), necesarios para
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
    X_val = resultados["X_light_val_norm"]

    X_test = np.vstack([X_light_test, X_dark_test])
    y_true = np.concatenate([np.zeros(len(X_light_test), dtype=int), np.ones(len(X_dark_test), dtype=int)]) #pulsos light (normales-0) y pulsos dark (anomalías-1)
    X_test_norm = (X_test - mean_if) / std_if

    print(f"Shape del conjunto de test: {X_test.shape}")

    # score_samples: valores más negativos = más anómalos (evaluado sobre
    # el conjunto de test, no visto en el entrenamiento)
    scores = modelo_if.score_samples(X_test_norm)

    print(f"Score medio light: {np.mean(scores[y_true == 0]):.4f} ± {np.std(scores[y_true == 0]):.4f}")
    print(f"Score medio dark:  {np.mean(scores[y_true == 1]):.4f} ± {np.std(scores[y_true == 1]):.4f}")

    # Detección de anomalías: percentil se calcula sobre el conjunto de validación propia,
    # igual criterio que PERCENTILE_THRESHOLD_GMM. score_samples bajo = camino corto = anomalía.
    val_scores = modelo_if.score_samples(X_val)
    threshold_if = np.percentile(val_scores, PERCENTILE_THRESHOLD_IF)
    print(f"Umbral (percentil={PERCENTILE_THRESHOLD_IF} de la validación Light): {threshold_if:.4f}")

    y_pred = (scores < threshold_if).astype(int)

    acc_if = accuracy_score(y_true, y_pred)
    report_if = classification_report(y_true, y_pred, target_names=["Normal", "Anomalía"])
    print(f"Accuracy (umbral por percentil de validación): {acc_if:.3f}")
    print(report_if)

    # Distribución de scores, con la línea del umbral (score_samples sin negar:
    # a la izquierda del umbral = anomalía, camino corto; a la derecha = normal, camino largo)
    plt.figure(figsize=(8, 4))
    plt.hist(scores[y_true == 0], bins=40, alpha=0.6, color='orange', density=True, label='Light')
    plt.hist(scores[y_true == 1], bins=40, alpha=0.6, color='black',  density=True, label='Dark')
    plt.axvline(threshold_if, color='red', linestyle='--', label=f'Threshold ({threshold_if:.3f})')
    plt.xlabel('Score de anomalía (score_samples — más bajo = camino más corto = más anómalo)')
    plt.ylabel('Densidad')
    plt.title('Distribución del score de anomalía — Isolation Forest')
    plt.legend()
    plt.grid(True, linewidth=0.4)
    plt.tight_layout()
    guardar_figura("isolation_forest_distribucion_score")
    plt.show()

    matriz_confusion(y_true, y_pred, "Matriz de confusión — Isolation Forest")

    # ROC: aquí se niega el score (-scores), pero solo porque roc_curve()
    # asume score alto = clase positiva (anomalía)
    scores_all = -scores

    fpr_if, tpr_if, _ = roc_curve(y_true, scores_all)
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
    guardar_figura("isolation_forest_roc")
    plt.show()

    print(f"Isolation Forest AUC: {roc_auc_if:.4f}")

    # Scatter plot PCA del espacio de trazas
    # A diferencia del GMM, aquí el PCA opera sobre las trazas directamente,
    # no sobre un vector de características extraídas manualmente.

    pca = PCA(n_components=2)
    X_all_2d = pca.fit_transform(X_test_norm)
    varianza = pca.explained_variance_ratio_

    n_light = len(X_light_test)  # X_test_norm está en orden [light_test, dark_test]

    # Score de anomalía como color continuo para los dark
    scores_dark_color = -scores[y_true == 1]  # más alto = más anómalo

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel izquierdo: coloreado por clase
    axes[0].scatter(X_all_2d[:n_light, 0],
                    X_all_2d[:n_light, 1],
                    c='orange', alpha=0.5, s=12, label='Light', zorder=3)
    axes[0].scatter(X_all_2d[n_light:, 0],
                    X_all_2d[n_light:, 1],
                    c='black', alpha=0.5, s=12, label='Dark', zorder=3)
    axes[0].set_xlabel(f'PC1 ({varianza[0]*100:.1f}%)')
    axes[0].set_ylabel(f'PC2 ({varianza[1]*100:.1f}%)')
    axes[0].set_title('PCA — Coloreado por clase')
    axes[0].legend()
    axes[0].grid(True, linewidth=0.4)

    # Panel derecho: coloreado por score de anomalía (solo dark)
    sc = axes[1].scatter(
        X_all_2d[n_light:, 0],
        X_all_2d[n_light:, 1],
        c=scores_dark_color, cmap='RdYlGn_r',
        alpha=0.7, s=15, zorder=3
    )
    axes[1].scatter(X_all_2d[:n_light, 0],
                    X_all_2d[:n_light, 1],
                    c='orange', alpha=0.3, s=8, label='Light', zorder=2)
    plt.colorbar(sc, ax=axes[1], label='Score de anomalía')
    axes[1].set_xlabel(f'PC1 ({varianza[0]*100:.1f}%)')
    axes[1].set_ylabel(f'PC2 ({varianza[1]*100:.1f}%)')
    axes[1].set_title('PCA — Score de anomalía (dark)')
    axes[1].legend()
    axes[1].grid(True, linewidth=0.4)

    plt.suptitle('Isolation Forest — Espacio de trazas (PCA 2D)', y=1.01)
    plt.tight_layout()
    guardar_figura("isolation_forest_pca_espacio_trazas")
    plt.show()

    resultados_if = {
        "modelo": modelo_if,
        "roc_auc_if": roc_auc_if,
        "fpr_if": fpr_if,
        "tpr_if": tpr_if,
        "scores_light": scores[y_true == 0],
        "scores_dark": scores[y_true == 1],
        "threshold_if": threshold_if,
        "y_pred": y_pred,
        "accuracy": acc_if,
        "classification_report": report_if,
    }

    return resultados_if

