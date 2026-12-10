"""Menú principal y orquestación del pipeline completo."""

from datos import cargar_datasets, estudio_datasets, mostrar_estructura_dataset, seleccionar_ventana_muestras
from modelo_autoencoders import entrenar_autoencoders, evaluar_autoencoders, visualizar_scatterplots_autoencoders
from modelo_cnn_binaria import entrenar_modelo_cnn, evaluar_cnn
from modelo_cnn_regresion import entrenar_cnn_regresion, evaluar_cnn_regresion
from modelo_gmm import entrenar_gmm, evaluar_gmm
from modelo_isolation_forest import entrenar_isolation_forest, evaluar_isolation_forest
from comparacion import comparar_modelos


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


PASOS_PREVIOS = {
    "2":  ["light_dataset_raw", "dark_dataset_raw"],
    "3":  ["LIGHT_PULSES"],
    "4":  ["LIGHT_PULSES"],
    "5":  ["X_light"],
    "6":  ["X_light"],
    "7":  ["X_light"],
    "8":  ["X_light"],
    "9":  ["X_light"],
    "10": ["roc_auc_cnn", "errores_autoencoders", "resultados_gmm", "resultados_if", "resultados_reg_eval"],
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


def main():

    # Variables de estado
    light_dataset_raw = None
    dark_dataset_raw  = None
    LIGHT_PULSES = None
    DARK_PULSES  = None
    X_light = X_dark = X_light_test = X_dark_test = None
    model = history = X_test_cnn = y_true_cnn = None
    y_proba = y_pred = roc_auc_cnn = fpr_cnn = tpr_cnn = None
    resultados_autoencoders = None
    errores_autoencoders    = None
    gmm = None
    resultados_gmm = None
    resultados_if = None
    resultados_reg = None
    resultados_reg_eval = None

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
            model, history, X_test_cnn, y_true_cnn = entrenar_modelo_cnn(X_light, X_dark, X_light_test, X_dark_test)
            y_proba, y_pred, roc_auc_cnn, fpr_cnn, tpr_cnn = evaluar_cnn(model, history, X_test_cnn, y_true_cnn)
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
            visualizar_scatterplots_autoencoders(resultados_autoencoders)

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
            resultados_reg = entrenar_cnn_regresion(X_light)
            resultados_reg_eval = evaluar_cnn_regresion(resultados_reg, X_light_test, X_dark_test)
        # --------------------------------------------------
        # 10. Comparación
        # --------------------------------------------------
        elif opcion == "10":
            print("\nComparación de modelos.")
            comparar_modelos(roc_auc_cnn, fpr_cnn, tpr_cnn,
                             errores_autoencoders["roc_auc_ae"], errores_autoencoders["fpr_ae"], errores_autoencoders["tpr_ae"],
                             resultados_gmm["roc_auc_gmm"], resultados_gmm["fpr_gmm"], resultados_gmm["tpr_gmm"],
                             resultados_if["roc_auc_if"], resultados_if["fpr_if"], resultados_if["tpr_if"],
                             resultados_reg_eval["roc_auc_reg"], resultados_reg_eval["fpr_reg"], resultados_reg_eval["tpr_reg"],
                             nombre_gmm=resultados_gmm["nombre_mejor_gmm"],
                             nombre_ae=errores_autoencoders["nombre_mejor_ae"])

        # --------------------------------------------------

        else:
            print("Opción no válida.")


main()
