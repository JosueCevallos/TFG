# Isolation Forest — explicación

Guía de comprensión del modelo antes/junto a la revisión de `entrenar_isolation_forest()` /
`evaluar_isolation_forest()` en `light_and_dark_models_classifyer_v5.py`.

## 1. ¿Qué es el modelo?

Isolation Forest es un método de detección de anomalías basado en un ensemble de árboles
aleatorios, pero con una idea de fondo distinta a GMM o a un autoencoder: en vez de modelar
una densidad de probabilidad (GMM) o aprender a reconstruir la señal (autoencoder), se basa
en una propiedad estructural muy simple:

> **Los puntos anómalos son fáciles de aislar; los puntos normales no.**

Si particionas el espacio de datos al azar repetidamente, un punto que está aislado y lejos
del resto (una anomalía) queda separado del resto con muy pocas particiones. Un punto que
está rodeado de muchos puntos parecidos (un punto normal, en una zona densa) necesita muchas
más particiones para quedar aislado, porque hay que "abrirse paso" entre todos sus vecinos.

No asume ninguna forma concreta de distribución (a diferencia del GMM, que asume una mezcla
de gaussianas) — por eso puede trabajar directamente sobre la traza completa (1200 muestras),
sin necesidad de extraer características a mano ni de estimar una matriz de covarianza en
alta dimensión (que sería inviable con los datos disponibles).

## 2. ¿Por qué no necesita extracción de características (a diferencia del GMM)?

La extracción manual de características (como hace el GMM con `extraer_caracteristicas()`:
`v_min`, `tau_rise`, `tau_decay`) no es un paso obligatorio del aprendizaje automático en
general — es una solución a un problema concreto del GMM, y cada uno de los otros dos modelos
de una sola clase del TFG resuelve la alta dimensión de la traza (1200 muestras) a su manera.

- **GMM:** con covarianza `'full'`, el número de parámetros por componente crece como D².
  Sobre 1200 dimensiones, cada campana tendría que estimar del orden de 720.000 parámetros
  (una matriz de covarianza 1200×1200) — inviable con los datos disponibles (la matriz saldría
  singular, no invertible). Por eso necesita reducir antes a un puñado de características.
- **Isolation Forest (este documento):** no estima ninguna densidad ni matriz de covarianza —
  solo hace particiones aleatorias eligiendo, en cada nodo de cada árbol, una característica y
  un umbral al azar. El número de parámetros del modelo depende del número de árboles y su
  profundidad, no de D². Por eso escala bien a datos de alta dimensión sin el problema
  estructural del GMM, y el script lo aprovecha explícitamente: entrena directamente sobre la
  traza completa, sin extraer características.
- **Autoencoder:** tampoco necesita que se la den calculada a mano — la aprende él solo. El
  espacio latente (la capa "cuello de botella") es, en esencia, una compresión de la traza
  aprendida automáticamente durante el entrenamiento, en vez de un vector de 3 números
  decidido de antemano por una fórmula fija.

En resumen: los tres modelos se enfrentan al mismo problema (1200 dimensiones, pocos datos
relativos a esa dimensión), pero solo el GMM necesita que alguien se lo resuelva a mano antes
de entrenar.

## 3. Arquitectura: cómo se construye

Un Isolation Forest es un **ensemble de árboles de aislamiento** (*isolation trees*, iTrees):

- Cada árbol se entrena sobre una **submuestra aleatoria** de los datos de entrenamiento
  (tamaño controlado por `max_samples`, `'auto'` en el script).
- Cada árbol se construye de forma totalmente aleatoria, al contrario que un árbol de
  decisión clásico (que elige la mejor partición según una métrica como la ganancia de
  información): en cada nodo, se elige **una característica al azar** y un **valor de corte
  al azar** entre el mínimo y el máximo de esa característica en ese nodo, dividiendo los
  datos en dos ramas. Esto se repite recursivamente hasta que cada punto queda solo en su
  propia hoja (o se alcanza una profundidad máxima).
- La **longitud del camino** (*path length*) de un punto en un árbol es el número de
  particiones necesarias para aislarlo — la profundidad a la que acaba su hoja.
- Esto se repite para `n_estimators` árboles (100 en el script), y se promedia la longitud
  de camino de cada punto sobre todos los árboles del bosque.
- `score_samples(X)` de sklearn convierte esa longitud de camino media (normalizada
  estadísticamente) en un score: **cuanto más corto el camino medio, más anómalo** (score
  más negativo, por convención de sklearn).

Hiperparámetros relevantes en el script (`N_ESTIMATORS`, `CONTAMINATION`, `RANDOM_STATE`):

- `n_estimators`: número de árboles del bosque — más árboles, estimación más estable del
  path length medio.
- `max_samples='auto'`: tamaño de la submuestra por árbol (sklearn usa `min(256, N)` por
  defecto con `'auto'`).
- `contamination`: la proporción de anomalías que se espera encontrar en los datos de
  **entrenamiento**. No afecta a `score_samples()` en absoluto — solo se usa para fijar el
  umbral interno del modelo (`offset_`), que es lo que usan `predict()` y
  `decision_function()`. Ver sección 5.

## 4. Cómo se aplica a la detección de anomalías (en este TFG)

Igual que GMM-Light y Autoencoder-Light, es un modelo de **una sola clase**: se entrena
únicamente con pulsos Light (`entrenar_isolation_forest()`), sin ver nunca Dark durante el
ajuste. Para una traza nueva (de test), el modelo calcula su camino medio de aislamiento
dentro del bosque entrenado solo con Light:

- Si la traza se parece a las Light de entrenamiento, necesita muchas particiones para
  aislarse (está en zona densa) → score alto (poco anómalo).
- Si la traza es distinta (p.ej. un pulso Dark, con una forma que el bosque nunca vio),
  se aísla con pocas particiones → score bajo/negativo (anómalo).

`evaluar_isolation_forest()` calcula este score sobre el conjunto de test combinado
(`X_light_test` + `X_dark_test`), igual criterio que el resto de modelos del TFG.

## 5. Reflexión: dos formas de convertir el score en una clasificación Light/Dark

Antes de implementar esto, no estaba claro si "tiene sentido" calcular un umbral y clasificar
con Isolation Forest igual que con GMM/autoencoders — sí tiene sentido, y hay dos caminos
distintos:

### Opción A — umbral nativo de sklearn (`contamination` / `offset_`)

`IsolationForest` ya trae su propio umbral interno, calculado durante el `fit()` a partir de
`contamination`. Hay dos formas equivalentes de usarlo:

- `modelo.predict(X)` → `1` (normal) o `-1` (anomalía). Internamente, sklearn ya hace
  exactamente la comparación `score_samples(X) < offset_` y recodifica el resultado a `-1`/`1`.
- Comparar **directamente** `score_samples(X)` contra `offset_`, sin pasar por `predict()`:
  `score_samples(x) < offset_` → anomalía (camino de aislamiento corto); `≥ offset_` → normal
  (camino largo). Es la lógica por defecto del propio modelo, expresada de forma explícita en
  vez de delegarla en la recodificación interna de `predict()`.

Ambas dan exactamente el mismo resultado (comprobado numéricamente) — la segunda es solo más
transparente, porque dice directamente "camino corto = anomalía" sin pasar por la convención
`-1`/`1` de sklearn.

En cualquier caso, `contamination` deja de ser un parámetro inerte: es literalmente el dial
que decide dónde sklearn coloca `offset_` durante el entrenamiento, asumiendo que un
`contamination`% de los datos de entrenamiento (Light) ya son anómalos.

### Opción B — percentil sobre una validación propia (mismo patrón que GMM/Autoencoders)

Reservar una parte de Light como validación (no vista en el entrenamiento, independiente del
test final), calcular su score, fijar el umbral como un percentil de esa distribución
(`np.percentile(val_scores, P)`), y clasificar el test comparando contra ese umbral — igual
lógica que `PERCENTILE_THRESHOLD_GMM` en el GMM. Más coherente visualmente con el resto del
proyecto (mismo tipo de gráfica histograma+umbral, mismo percentil ajustable a mano), pero
ignora el mecanismo propio de sklearn y requiere reservar explícitamente una porción de Light
para calibrar el umbral (independiente del test).

### Diferencia conceptual entre ambas

No son lo mismo, aunque midan "lo mismo" en espíritu:

- **Opción A**: el umbral se fija con estadísticas internas del propio Isolation Forest
  durante el entrenamiento, asumiendo de antemano qué fracción de los datos de entrenamiento
  son anómalos (`contamination`).
- **Opción B**: el umbral se fija empíricamente a partir de cómo se distribuye el score en un
  conjunto de validación genuinamente normal, sin asumir ninguna fracción de contaminación de
  antemano — el mismo criterio que ya se usa en GMM y autoencoders.

### Estado de la implementación

Se ha implementado la **Opción A** en `evaluar_isolation_forest()`, con la variante
"transparente" descrita arriba: `threshold_if = modelo_if.offset_` (sin negar) y
`y_pred = (score_samples < threshold_if)`, en vez de pasar por `predict()`. Comprobado
numéricamente que da el resultado idéntico a `predict()`. También el histograma de la
distribución de scores se pinta ahora en el espacio natural de `score_samples` (sin negar):
a la izquierda del umbral (score bajo, camino corto) = anomalía; a la derecha (score alto,
camino largo) = normal.

Nota: la curva ROC sigue calculándose con el score negado (`-score_samples`) — pero esto es
únicamente porque `roc_curve()` de sklearn asume por convención "score alto = clase positiva
(anomalía)", no porque la lógica de clasificación en sí use el score negado.

La Opción B queda pendiente de probar para comparar ambos criterios de umbral sobre los
mismos datos.
