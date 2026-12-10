# Errores detectados — `light_and_dark_models_classifyer_v5.py`

Revisión completa del script (1835 líneas). Se listan de más a menos grave.

## 🔴 Bug crítico 1 — Offset de baseline no se aplica al conjunto de test

**Ubicación:** `seleccionar_ventana_muestras` (líneas ~403-421)

```python
for traza in LIGHT_PULSES[:n_samples]:
    offset = np.mean(traza[:inicio]) if inicio > 0 else 0.0
    trazas_light.append(traza[inicio:fin] - offset)      # train: SÍ resta offset
...
for traza in LIGHT_PULSES[n_samples:]:
    #offset = np.mean(traza[:inicio]) if inicio > 0 else 0.0
    trazas_light_test.append(traza[inicio:fin])           # test: NO resta offset (comentado)
```

Las trazas de **entrenamiento** se corrigen de baseline (se les resta la media de la
zona previa a la ventana), pero las de **test** no — el cálculo del offset está
comentado. Esto significa que todo lo que se evalúe contra `X_light_test` /
`X_dark_test` (CNN binaria, autoencoders, comparación final) ve datos con un
preprocesado distinto al usado en entrenamiento, lo que puede degradar o falsear
todas las métricas de evaluación.

**Estado:** corregido — se descomenta el cálculo del offset y se resta también en
el conjunto de test.

## 🔴 Bug crítico 2 — GMM: normalización de DARK con su propio scaler

**Ubicación:** `entrenar_gmm` (líneas ~1143-1144)

```python
F_light_train_norm, F_light_test_norm, scaler_gmm = normalizar_caracteristicas(F_light_train, F_light_test)
F_dark_train_norm, F_dark_test_norm, scaler_dark =  normalizar_caracteristicas(F_dark_train, F_dark_test)
```

El docstring dice explícitamente "Normalización: parámetros calculados solo con
light", pero el código ajusta un **scaler independiente sobre dark**
(`scaler_dark`) en vez de reutilizar `scaler_gmm.transform(F_dark_test)`. Como el
GMM se entrena únicamente con features light normalizadas con `scaler_gmm`,
evaluar dark con su propia normalización recentra artificialmente sus
características, reduciendo la separación real entre clases y falseando el AUC
calculado en `evaluar_gmm`.

**Estado:** corregido — dark se normaliza ahora con `scaler_gmm` (el scaler
ajustado sobre light).

## 🟠 Bug funcional — `PASOS_PREVIOS` desalineado

**Ubicación:** líneas ~180-193

| Opción | Exigía antes | Ahora exige |
|---|---|---|
| 2 (Cargar datasets) | *(sin entrada)* | `light_dataset_raw`, `dark_dataset_raw` |
| 9 (Entrenar GMM) | `resultados_autoencoders` | `X_light` |
| 10 (Evaluar GMM) | `X_light` | `gmm` |
| 11 (Isolation Forest) | `gmm` | `X_light` |
| 13 (Comparación) | `X_light` | `roc_auc_cnn`, `errores_autoencoders`, `resultados_gmm`, `resultados_if`, `roc_auc_reg` |

La lista correcta para "Comparación" estaba guardada bajo la clave `"14"`, opción
que no existe en el menú (código muerto). Consecuencias reales: se podía entrar en
"10. Evaluación GMM" sin haber entrenado el GMM y el programa petaba con
`TypeError`; igual con "13" si faltaba algún resultado. Tampoco existía entrada
para la opción "2. Cargar datasets": si se ejecutaba sin haber pasado antes por la
opción "1", `light_dataset_raw` / `dark_dataset_raw` eran `None` y
`preparacion_datos` petaba.

**Estado:** corregido — se realinean las claves 9-13, se añade la clave 2 y se
elimina la clave muerta 14.

## 🟡 Bug metodológico menor — normalización del test set en CNN binaria

**Ubicación:** `preparar_datos_cnn_binaria` (línea ~535)

```python
X = ((X - np.mean(X)) / np.std(X))[..., np.newaxis]                    # train: stats propios (correcto)
X_test = ((X_test - np.mean(X_test))/np.std(X_test))[..., np.newaxis]  # test: stats propios (¡debería usar los de train!)
```

Lo habitual es normalizar el test con la media/std calculadas sobre train, no
recalcularlas sobre el propio test. Aquí se recalculan de forma independiente, lo
cual es inconsistente con el resto del pipeline (autoencoders, Isolation Forest y
CNN regresión sí reutilizan las estadísticas del conjunto de referencia
correctamente).

**Estado:** corregido — `X_test` se normaliza ahora con la media/std calculadas
sobre `X` (train).

## ⚪ Detalle cosmético — nombre de variable engañoso

**Ubicación:** `main()`, línea ~119

El 5º valor devuelto por `evaluar_cnn` es en realidad `tpr_cnn`, pero se guardaba
en una variable llamada `fnr_cnn`. No rompía nada (se pasaba posicionalmente bien
a `comparar_modelos`), pero el nombre confundía al leer el código.

**Estado:** corregido — renombrada a `tpr_cnn`.

## 🔴 Bug crítico 3 — `evaluar_gmm()` ya no calcula AUC/ROC: `KeyError` en la opción 10

**Ubicación:** `evaluar_gmm` (~línea 1577)

Tras simplificar la función para centrarse en la clasificación por umbral fijo
(percentil 5 del score de validación), `evaluar_gmm()` dejó de calcular
`roc_curve`/`auc` y de elegir la mejor variante (light/dark/combined). El
diccionario que devuelve (`informes`) solo tiene `threshold`, `val_scores`,
`test_scores`, `y_true`, `y_pred`, `confusion_matrix`, `classification_report`
y `accuracy` por variante — ya no existen las claves `roc_auc_gmm` / `fpr_gmm`
/ `tpr_gmm` / `nombre_mejor_gmm`.

`main()` (opción 10) sigue leyendo esas claves:
```python
comparar_modelos(..., resultados_gmm["roc_auc_gmm"], resultados_gmm["fpr_gmm"],
                 resultados_gmm["tpr_gmm"], ..., nombre_gmm=resultados_gmm["nombre_mejor_gmm"])
```
→ `KeyError` en cuanto se ejecuta la opción 10 después de entrenar/evaluar el GMM.

Además de romper la opción 10, se pierde la métrica (AUC) independiente del
umbral que el resto de modelos del proyecto (CNN, autoencoders, Isolation
Forest, CNN regresión) sí reportan para poder comparase entre sí sin que el
umbral elegido sesgue la comparación.

Efectos colaterales menores de la misma simplificación: `calcular_scores_gmm()`
ha quedado sin ningún llamador (código huérfano — `evaluar_gmm()` ahora usa
`modelo.score_samples()` directamente), y el docstring de `evaluar_gmm()` sigue
describiendo el retorno antiguo (`roc_auc_gmm`/`fpr_gmm`/`tpr_gmm`/`nombre_mejor_gmm`).

**Estado:** pendiente de corregir.

## 🟡 Bug metodológico — fuga de datos por normalizar antes de dividir train/val (GMM y Autoencoders)

**Ubicación:** `entrenar_gmm` (~líneas 1524-1530) y `prepara_datos_autoencoder` (~líneas 818-824)

En ambas funciones el `scaler` se ajusta (`fit`) sobre el conjunto **completo**
de entrenamiento, y solo después se separa el 20% que se usará como
validación:

```python
# entrenar_gmm (patrón repetido para light/dark/combined)
F_light_norm, F_light_test_norm, scaler_light = normalizar_caracteristicas(F_light, X_test)  # fit sobre TODO F_light
F_light_train, F_light_val = train_test_split(F_light_norm, test_size=0.2, random_state=42)   # split DESPUÉS

# prepara_datos_autoencoder (patrón repetido para light/dark/combined)
X_norm = scaler.fit_transform(X_base)[..., np.newaxis]        # fit sobre TODO X_base
X_train, X_val = train_test_split(X_norm, test_size=0.2, random_state=42)  # split DESPUÉS
```

El 20% que acaba en `X_val`/`F_*_val` contribuye a calcular las estadísticas
con las que luego se normaliza a sí mismo — exactamente la misma clase de fuga
de información que ya se documentó y corrigió una vez en este proyecto (ver
Bug crítico 2 y el borrador de conclusiones del TFG). El orden correcto es
dividir primero y normalizar después, usando solo las estadísticas de train
(como ya hace, p.ej., `preparar_datos_cnn_binaria`).

Nota sobre severidad relativa: en el autoencoder el riesgo es mayor que en el
GMM, porque usa `MinMaxScaler` (mínimo/máximo, determinados por un único punto
extremo) sobre 1200 columnas, frente al `StandardScaler` (media/desviación,
promediada sobre todos los puntos) usado en el GMM sobre solo 3 características.

**Estado:** corregido — en ambas funciones se divide train/val antes de
ajustar el scaler, que ahora se fija solo con las estadísticas de train.

## 🔵 Observación de análisis — Autoencoder Light: anomalías no detectadas muy cerca del umbral

**Ubicación:** depuración manual de `evaluar_autoencoders()` (threshold=0.0817340108432057)

No es un bug del código — es una reflexión surgida al depurar manualmente los resultados del
Autoencoder Light (75 anomalías no detectadas, varias con error de reconstrucción muy próximo
al umbral, p.ej. 0.08137219 frente a 0.08173401).

El hecho de que existan casos tan cercanos al umbral no debería interpretarse como un fallo
menor del modelo, sino como una consecuencia esperable de fijar un corte duro sobre un score
continuo: siempre habrá pulsos a uno u otro lado por un margen mínimo. Es posible desplazar el
umbral (bajando el percentil de la validación) para capturar estos casos, pero a costa de
aumentar los falsos positivos sobre Light — el mismo compromiso recall/precisión observado en
el resto de modelos, que motivaría calibrar el umbral de forma más rigurosa (p.ej. vía el
índice de Youden sobre la curva ROC, en vez de un percentil fijo). Sin embargo, antes de
ajustar el umbral conviene considerar una lectura alternativa: estos casos "casi detectados"
podrían no ser ruido del modelo, sino precisamente el subconjunto de pulsos Dark físicamente
parecidos a Light (los fotones de cuerpo negro cercanos a 1064 nm, indistinguibles por la
resolución energética del TES) que ya se documenta como hallazgo transversal en las
conclusiones de este trabajo — si un pulso Dark es casi idéntico a uno Light, es razonable que
su error de reconstrucción caiga cerca del umbral de "normalidad", no por limitación del
autoencoder, sino porque el pulso es, en la práctica, casi normal.

**Estado:** sin acción por ahora — el usuario sigue la depuración manual por su cuenta.
