"""Modelo de mezcla de gaussianas (GMM) para detección de anomalías por log-verosimilitud."""

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
from config import PERCENTILE_THRESHOLD_GMM
from datos import guardar_figura
from evaluacion_comun import curva_roc_y_AUC, histograma_error_reconstruccion, matriz_confusion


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
    guardar_figura(nombre_figura)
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
    #y_true_combined = y_true_combined[indices_test]

    # División train/val de cada conjunto (sobre las características SIN normalizar,
    # para que el scaler no vea nunca los datos de validación)
    F_light_train_raw, F_light_val_raw = train_test_split(F_light, test_size=0.2, random_state=42)
    F_dark_train_raw,  F_dark_val_raw  = train_test_split(F_dark,  test_size=0.2, random_state=42)
    F_both_train_raw,  F_both_val_raw  = train_test_split(F_both,  test_size=0.2, random_state=42)

    # Normalización: cada variante usa los estadísticos de SU PROPIO conjunto de entrenamiento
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

