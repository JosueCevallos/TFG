# Traducción — `article_TES.pdf` (artículo de referencia del TFG)

Traducción de las secciones 1 (Introduction), 2 (Experimental data), 7 (Black-body photons
and training confusion) y 8 (Conclusions and outlook). Se omiten las fórmulas/ecuaciones
numeradas del artículo; se mantienen los símbolos y nombres de variables (τ_rise, τ_decay,
V_min, etc.) donde aparecen de forma descriptiva.

---

## 1. Introducción

*(Nota: el párrafo siguiente es la línea final del resumen (abstract) de la página 1, previa
al encabezado de la Introducción — se incluye porque apareció en el rango de páginas leído.)*

Aunque los resultados presentados y las conclusiones asociadas se obtienen para un TES
diseñado para usarse en el experimento ALPS II, deberían ser igualmente válidos para
cualquier dispositivo cuya señal de salida pueda considerarse una traza temporal univariante.

Los sensores de borde de transición (TES, por sus siglas en inglés) son microcalorímetros
superconductores polarizados en voltaje dentro de la región de transición de fase
superconductora, donde la resistencia del TES cambia bruscamente con la temperatura. Aquí,
la absorción de un único fotón calienta el TES lo suficiente como para producir un cambio
significativo en su corriente de polarización. Estas perturbaciones de corriente se detectan
mediante un dispositivo superconductor de interferencia cuántica (SQUID) acoplado
inductivamente. A diferencia de otros detectores de fotón único, como los detectores de
nanohilo superconductor de fotón único (SNSPD), los TES son capaces de medir la energía de
los fotones absorbidos en un amplio rango de longitudes de onda. Su resolución energética,
junto con una alta eficiencia cuántica y tiempos muertos del orden de microsegundos, hace de
los TES herramientas importantes y ampliamente usadas en computación cuántica, experimentos
de física de partículas, espacio y astrofísica, y búsquedas de materia oscura.

Está previsto usar un TES en una futura campaña de medición del experimento *Any Light
Particle Search II* (ALPS II) en DESY Hamburgo (Alemania). ALPS II busca probar la existencia
de axiones y partículas tipo axión (ALPs) y es, esencialmente, un experimento de *luz
brillando a través de una pared* (*light shining through a wall*), consistente en un potente
haz láser de 1064 nm dirigido hacia una *cavidad de producción* resonante de 106 m de
longitud, dentro de un campo magnético de 5,3 T. Mientras que la propagación de la luz queda
bloqueada por una pared opaca, la oscilación fotón-axión propuesta teóricamente permitiría que
fotones de 1064 nm reconvertidos emerjan al otro lado de la barrera óptica, en una *cavidad de
regeneración* (simétrica a la de producción). La detección de estos fotones reconvertidos
requiere un esquema de detección extremadamente sensible, alcanzable con TES. La sensibilidad
objetivo para la tasa de conversión se sitúa en el rango de 10⁻⁵ Hz (un fotón por día),
fijando el límite superior de la tasa de fondo requerida para una detección estadísticamente
significativa de axiones y ALPs dentro del tiempo de medición prácticamente viable de 20 días.

En los últimos años, los métodos de aprendizaje automático (ML) se han consolidado como
herramientas útiles en diversos campos de la física. Los enfoques de ML se han aplicado
ampliamente a tareas asociadas con experimentos de física de partículas, incluyendo análisis
de datos de alto nivel, etiquetado de jets (*jet tagging*) y simulación de datos. En
particular, el análisis de trazas temporales mediante ML se ha implementado extensamente en
espectroscopía nuclear, donde las redes neuronales han demostrado un rendimiento significativo
en la supresión de ruido. Recientemente, los métodos de ML también se han usado para detectar
indicios de partículas tipo axión en el LHC y en medidas de dispersión de púlsares, y está
previsto implementarlos para analizar datos en el experimento de materia oscura directa
SuperCDMS. De especial relevancia para nuestro interés, Manenti *et al.* han aplicado
recientemente modelos de ML no supervisados para estudiar el fondo de un sistema TES que no
está conectado al exterior de un criostato mediante fibra óptica (*fondo intrínseco*).
Reportan que la mayoría de los pulsos de fondo observados se originan de eventos de alta
energía asociados a decaimientos radiactivos y partículas secundarias de rayos cósmicos. Los
recuentos de fondo (*dark counts*) resultantes son fáciles de distinguir de los disparos de
fotones de baja energía simplemente comparando las formas de los pulsos, como ya se concluyó
en nuestro trabajo previo. Esto se debe a que la energía liberada por los distintos eventos de
alta energía probablemente se deposita en el sustrato subyacente en vez de en el propio TES.
Debido a la difusión lenta del calor desde el sustrato hacia el TES, los recuentos de fondo
intrínsecos tienen tiempos de subida y bajada significativamente mayores en comparación con
los pulsos típicos inducidos por fotones, donde la energía se deposita directamente en el TES.

Mientras que los modelos de ML no supervisados se han usado principalmente para una
categorización cualitativa de los pulsos registrados, los modelos de ML supervisados están
mejor preparados para la supresión cuantitativa real del fondo. Cabe esperar que los modelos
de ML supervisados de última generación superen la capacidad de las técnicas tradicionales de
procesamiento de datos. Hemos implementado esto con éxito en el pasado para el *fondo
intrínseco*. En este trabajo, ampliamos ese estudio considerando también el *fondo extrínseco*,
presente cuando una fibra óptica conecta el entorno del laboratorio con el TES dentro del
refrigerador de dilución. Esto introduce principalmente un fondo adicional resultante de la
radiación de cuerpo negro acoplada por la fibra. Los fotones de cuerpo negro se han
identificado como el fondo limitante de nuestro montaje experimental, y se han abordado
previamente mediante un análisis clásico basado en cortes (*cut-based*), sin recurrir a
aprendizaje automático. Queremos señalar que la tasa de fondo de cuerpo negro está, en última
instancia, determinada por la resolución energética del TES, ya que una mayor resolución
energética (un valor cuantitativo menor) permite una distinción más fiable entre la señal y
los fotones de fondo. Así, distintos métodos de análisis que aborden la supresión de ruido de
forma diferente pueden tener efectos significativos en las tasas de fondo. Por ejemplo, hemos
encontrado previamente que realizar los ajustes a los pulsos medidos del TES en el dominio de
la frecuencia, en vez de en el dominio temporal, resulta en una mejora de 2 veces en la
resolución energética.

En este trabajo, por primera vez, intentamos mejorar aún más el rechazo de fotones cercanos a
1064 nm usando redes neuronales convolucionales (CNN), consideradas el modelo de aprendizaje
automático de última generación para la clasificación de series temporales univariantes.
Finalmente, el objetivo es alcanzar una tasa de fondo por debajo de 10⁻⁵ Hz manteniendo una
tasa tolerable de pulsos de señal correctamente clasificados (eficiencia de análisis). Las CNN
amplían la arquitectura de los perceptrones multicapa convencionales (redes neuronales
feed-forward) mediante la introducción de capas convolucionales que aplican distintos filtros
(kernels) a los datos de entrada, permitiendo la extracción eficiente de patrones espaciales (o
temporales). Las CNN siguen siendo la tecnología subyacente detrás de los modelos de
clasificación de imágenes de última generación, cubriendo también los clasificadores de series
temporales univariantes más avanzados. En consecuencia, se espera que las CNN muestren el mejor
rendimiento en la supresión de los disparos de fondo. Una ventaja importante de las CNN es que
permiten un análisis de los pulsos registrados independiente del modelo, ya que no es
necesario recurrir a funciones de ajuste sobre los datos. Utilizaremos las CNN como
clasificadores binarios entrenados para distinguir entre *pulsos de luz* (*light pulses*)
inducidos por fotones de 1064 nm y *pulsos de fondo* (*dark pulses*) inducidos por cualquier
otra fuente de fondo. Estos clasificadores se combinan después en un conjunto (*ensemble*) para
estudiar cuantitativamente las fuentes de fondo que resultan particularmente difíciles de
distinguir de los pulsos de luz, y para ver si las CNN pueden usarse para una supresión de
fondo adicional.

El manuscrito se organiza como sigue: en la Sección 2 describimos nuestro montaje
experimental y cómo se obtuvieron los datos experimentales usados en este trabajo. A
continuación, en la Sección 3 presentamos una descripción detallada de la arquitectura global
de la CNN considerada y explicamos cómo usamos los datos medidos experimentalmente para
entrenarla y evaluar su rendimiento. También se presentan los detalles de la optimización de
hiperparámetros de la CNN. El rendimiento de la CNN optimizada se analiza y se afina aún más en
la Sección 4. A continuación, evaluamos el rendimiento real del modelo en la clasificación de
los pulsos de luz y de fondo en la Sección 5, y estudiamos en detalle los pulsos de fondo
observados en la Sección 6. Finalmente, discutimos la confusión en el entrenamiento de la CNN
inducida por la fuente de fondo en la Sección 7, antes de resumir las conclusiones finales en
la Sección 8.

---

## 2. Datos experimentales

Todos los datos experimentales se midieron usando un chip TES basado en wolframio, fabricado
en el National Institute of Standards and Technology (NIST). El punto de trabajo del TES
polarizado en voltaje se fijó en el 30% de su resistencia en estado normal, y su corriente fue
monitorizada por un SQUID acoplado inductivamente de bucle cerrado en flujo (fabricado por
Physikalisch Technische Bundesanstalt; PTB), con un producto ganancia-ancho de banda de 5 GHz
a una frecuencia de muestreo de 50 MHz. Los fotones absorbidos por el TES se detectaron
entonces como pulsos en la tensión de salida del SQUID, V_out(t). El módulo TES+SQUID se operó
dentro de un refrigerador de dilución Bluefors SD a una temperatura base de 25 mK. El diagrama
de circuito efectivo del montaje TES usado se ilustra en la Fig. 1(a), mientras que la
estructura de capas del TES, optimizada para la detección de fotones de 1064 nm, se presenta
en la Fig. 1(b). En la Fig. 1(c) se muestra una fotografía del módulo TES+SQUID instalado en
el refrigerador de dilución.

Para reconocer las formas de los pulsos V_out(t) de fotones de 1064 nm, primero recogimos
datos iluminando el TES con una fuente láser de 1064 nm muy atenuada durante un total de 5 s.
La luz del láser se acopló al TES mediante una fibra óptica monomodo HI1060. Durante este
intervalo de tiempo, se registraron un total de 4722 pulsos por encima del umbral de disparo
de 10 mV, donde cada traza temporal corresponde a una ventana de 200 µs con 10⁴ muestras
(frecuencia de muestreo de 50 MHz). Las trazas registradas se prefiltraron discriminando
pulsos dobles, detectando máximos locales a partir de la derivada de una traza temporal según
criterios específicos de altura, prominencia y espaciado. Esto nos dejó con 3928 pulsos de
fotón único disparados. Realizamos ajustes en el dominio temporal usando una función
fenomenológica *(se omite la ecuación del artículo, que describe un pulso fotónico centrado en
t₀ = t − τ_rise, con una amplitud A_ph proporcional a la amplitud del pulso, y determinado por
los tiempos de subida y bajada τ_rise y τ_decay, respectivamente)*. La distribución obtenida de
τ_rise y τ_decay se usará para determinar los cortes. También se considera el error χ²_ph
asociado al ajuste realizado. Además, también hemos considerado una función de ajuste de la
*Small Signal Theory* *(se omite la ecuación)*, donde los parámetros A_FFT, τ₊ y τ₋ son
análogos a A_ph, τ_rise y τ_decay del modelo fenomenológico introducido antes. Si bien ajustar
esta segunda ecuación en el dominio temporal es inestable, hemos realizado el ajuste en el
dominio de la frecuencia, en particular debido a la sencilla transformada de Fourier de dicha
ecuación. Los parámetros de ajuste obtenidos se usaron después para calcular la altura de pico
asociada (V_min,FFT), que también se considera para el filtrado de los pulsos. Este parámetro
concreto se eligió porque su distribución asociada para los pulsos de luz ha dado, previamente,
la mejor resolución energética alcanzada para nuestro TES. El error χ²_FFT asociado a los
ajustes en el dominio de la frecuencia también se considera para el filtrado.

Para mitigar los efectos de los procesos de dispersión y los efectos ópticos no lineales (que
pueden alterar la longitud de onda de los fotones emitidos por el láser) sobre el proceso de
entrenamiento, sometimos los 3928 disparos de fotón único a un filtrado menor. Esto se hizo
incluyendo únicamente los pulsos cuyos τ_rise, τ_decay y V_min,FFT estuvieran simultáneamente
dentro de los cuantiles 0,1%–99,9% de sus distribuciones asociadas, estando a la vez un 0,76%
(30) de los disparos filtrados por debajo del cuantil 99,9%. Esto resultó en un total de 3898
pulsos usados para el entrenamiento y la evaluación de las CNN.

Los 3898 pulsos filtrados se post-procesaron además eliminando un posible desplazamiento de
tensión (*offset*), desplazando los valores registrados de V_out(t) según el valor medio de
tensión medido entre t = 0–24 µs. Las formas de onda se truncaron a una ventana temporal de 24
µs (correspondiente a 1200 muestras), localizando el mínimo del pulso e incluyendo las 300
muestras anteriores y las 900 posteriores. Esto asegura que capturamos por completo los pulsos
inducidos por fotones de 1064 nm dado su tiempo de subida y bajada promedio (ver Fig. 2(a)).
Como es evidente, nos esforzamos en minimizar la ventana temporal (y el número de muestras)
para limitar la carga computacional de las CNN. Las formas de onda no se remuestrearon antes
de entrenar las CNN, para evitar cualquier pérdida de información. A lo largo del resto del
manuscrito, nos referiremos a estas trazas temporales inducidas por fotones de 1064 nm como
*pulsos de luz* (*light pulses*). El pulso de luz promedio medido se presenta en la Fig. 2(a),
junto con el ejemplo de un pulso individual en el recuadro de la figura, que ilustra además el
ruido de línea base presente en las mediciones.

Justo después de medir los pulsos de luz, procedimos a medir el fondo extrínseco durante un
período de dos días, usando la misma configuración del sistema salvo por desconectar la fibra
óptica de la fuente láser y sellar su extremo abierto con una cubierta metálica. Se observó un
total de 8872 eventos de fondo que excedían el umbral de disparo de 10 mV. Si bien todos estos
pulsos se incluyeron como datos de entrenamiento y evaluación para las CNN sin aplicar ningún
corte, se post-procesaron de la misma forma que los pulsos de luz, eliminando los
desplazamientos de tensión y recortando las ventanas temporales como se describió antes. Cabe
señalar que, para los pulsos con tiempos de subida y bajada grandes, típicamente originados por
fuentes de fondo intrínsecas, la ventana temporal recortada puede ser demasiado estrecha para
representar el pulso completo. Aun así, en cualquier caso estos pulsos habrían sido muy
fácilmente distinguibles de los pulsos de luz. Nos referiremos a todos los pulsos de fondo
registrados como *pulsos de fondo* (*dark pulses*) durante el resto del manuscrito. El pulso de
fondo promedio medido se presenta en la Fig. 2(a).

En resumen, tras la limpieza de datos quedamos con 3898 pulsos de luz y 8872 pulsos de fondo,
resultando en un tamaño total del conjunto de datos de 12.770, que se usará para el
entrenamiento y la evaluación de las CNN. Antes de continuar, queremos caracterizar más a fondo
las diferencias entre los pulsos de luz y de fondo mediante un Análisis de Componentes
Principales (PCA), con el fin de detectar cualquier posible solapamiento entre los clústeres
resultantes de luz y fondo que indique la presencia de fondo fotónico. Hemos hecho esto
asociando a cada pulso...

**Figura 2 (descripción):** (a) El pulso de luz promedio medido y los pulsos de fondo
promedio, donde las regiones sombreadas representan las desviaciones estándar asociadas. El
recuadro presenta un pulso de luz elegido al azar como ejemplo de la forma de la señal y el
ruido. (b) Diagrama de dispersión del PCA, mostrando la proyección de los vectores de
características de los pulsos (τ_rise, τ_decay, χ²_ph, V_min,FFT, χ²_FFT) sobre las dos
primeras componentes principales (PC1 y PC2). El recuadro muestra un acercamiento al clúster
asociado a los pulsos de luz, mostrando solapamiento con algunos de los pulsos de fondo medidos
en el fondo extrínseco.

---

## 7. Fotones de cuerpo negro y confusión en el entrenamiento

*(Contexto de la Sección 6, no solicitada pero referenciada directamente aquí: el pulso de
fondo mal clasificado promedio (Fig. 9(a)) se parece mucho al pulso de luz promedio, sugiriendo
una fuente de la misma naturaleza; el diagrama PCA (Fig. 9(b)) muestra que la mayoría de los
160 pulsos de fondo mal clasificados están agrupados muy cerca de los pulsos de luz —
solo unos 14 de esos 160 quedan claramente fuera del clúster rojo definido por los pulsos de
luz.)*

En la sección anterior concluimos que la gran mayoría de los pulsos de fondo mal clasificados
son, en última instancia, fotones cercanos a 1064 nm. Si bien estos son físicamente
indistinguibles de los pulsos de luz dada la resolución energética del TES, entrenar las CNN
para que aprendan a clasificarlos como pulsos de fondo evidentemente causa confusión. Los
efectos perjudiciales de este *ruido de etiquetas* (*label noise*) han sido ampliamente
estudiados. Si bien una pequeña fracción de etiquetas corruptas puede resultar en una mejora
del rendimiento al actuar como una forma de regularización, su efecto sobre el aprendizaje es,
en general, perjudicial. Esto es particularmente cierto para las CNN aquí estudiadas, que ya
están reguladas mediante la capa de *dropout*.

En consecuencia, los rendimientos de clasificación reportados de las CNN en las secciones
anteriores deberían considerarse como límites inferiores, con margen de mejora adicional al
entrenar con un conjunto de datos ideal y no distorsionado. Para demostrar esto, reetiquetamos
los valores objetivo de los 160 pulsos de fondo mal clasificados de la sección anterior como
luz (valor objetivo 0 → 1) y usamos estos datos para reentrenar un conjunto de 10 CNN
exactamente como en la Sección 6 (*ensemble #2*, ver Fig. 6(b)). Cabe señalar que los 160
pulsos de fondo mal clasificados forman un subconjunto de los datos de prueba usados en la
Sección 6, y en consecuencia algunos disparos de fotones de cuerpo negro cercanos a 1064 nm
pueden seguir sin identificarse dentro del conjunto de entrenamiento. Además, de esos 160
pulsos de fondo mal clasificados, unos 14 no estaban claramente agrupados en la vecindad de los
pulsos de luz, por lo que podrían no corresponder a fotones de cuerpo negro cercanos a 1064 nm.
En cualquier caso, reetiquetamos la totalidad de esos 160 pulsos de fondo previamente mal
clasificados como luz, tras lo cual la gran mayoría de los recuentos de fondo disparados por
fotones cercanos a 1064 nm deberían haber quedado resueltos. Si bien el conjunto de datos sigue
estando algo distorsionado, cabe esperar observar una mejora en el rendimiento de la CNN al
entrenar con el conjunto de datos reetiquetado, si efectivamente existía confusión en el
entrenamiento.

Así, procedemos a reentrenar el *ensemble #2* de CNN (Fig. 6(b)) usando el conjunto de datos
con los 160 pulsos de fondo reetiquetados, basado en la Sección 6. El conjunto de datos global
contiene ahora 3898 + 160 = 4058 pulsos de luz y 8872 − 160 = 8712 pulsos de fondo, que se
dividen a continuación en datos de entrenamiento y de prueba según la Fig. 4. Al hacer esto, la
puntuación F1 mejora desde la estimada previamente, ⟨F1⟩ = 0,961 ± 0,005 (Tabla 2), hasta
⟨F1⟩ = 0,974 ± 0,004. Evidentemente, la puntuación S promedio también mejora gracias a la
discriminación de fondo adicional, de ⟨S⟩ = 0,95 ± 0,23 a ⟨S⟩ = 1,61 ± 0,58 (ε_a = 85,5% y
n_b = 0,17 mHz), pero aun así no logra superar al análisis basado en cortes tras reetiquetar
los disparos presuntamente de cuerpo negro. La mejora observada en la puntuación F1 (ver
sección 3.2) es evidencia directa de que el rendimiento de la CNN está limitado por la
confusión en el entrenamiento causada por la presencia de disparos de fotones de cuerpo negro
cercanos a 1064 nm en el fondo extrínseco medido. Cabe señalar que la presencia de disparos de
fotones de cuerpo negro cercanos a 1064 nm en el conjunto de datos de fondo también impone un
límite físico al rendimiento de clasificación del análisis basado en cortes. De forma análoga
al entrenamiento de las CNN, las distribuciones gaussianas sesgadas que determinan las regiones
de corte se calcularon usando 1000 pulsos de luz elegidos al azar, sin ninguna influencia del
conjunto de datos de fondo que contiene los pulsos de fondo mal etiquetados (ver Sección 5.1).
Tras fijar las regiones de corte, la puntuación S se calculó usando el resto de los datos,
incluyendo todos los disparos de fotones de cuerpo negro cercanos a 1064 nm. Aun así, el
análisis basado en cortes supera significativamente a las CNN. Dado que previamente concluimos
que una optimización inadecuada de hiperparámetros probablemente no limita el rendimiento de
las CNN (ver Sección 3.3), esto sugiere que el rendimiento de la CNN está limitado por el
proceso de entrenamiento debido a la presencia de pulsos de fondo mal etiquetados.

---

## 8. Conclusiones y perspectivas

Nuestro objetivo ha sido mejorar la significancia de detección de un TES analizando las trazas
temporales univariantes medidas experimentalmente, disparadas tanto por fotones láser de 1064
nm (luz) como por eventos de fondo extrínseco (fondo), usando un clasificador binario basado en
CNN. Tras la optimización de hiperparámetros, el conjunto de CNN resultó en una significancia
de detección promedio de ⟨S⟩ = 0,95 ± 0,23, siendo aún superado por nuestro análisis (no
basado en ML) basado en cortes, usado previamente, en un 36%.

Hemos concluido que es poco probable que una optimización inadecuada de hiperparámetros limite
el rendimiento de la CNN. Mientras tanto, nuestros hallazgos sugieren que el rendimiento
limitado puede atribuirse a la confusión en el entrenamiento introducida por los disparos de
fotones de cuerpo negro cercanos a 1064 nm presentes en el fondo extrínseco. La sensibilidad de
la CNN a los datos de entrenamiento usados se manifiesta particularmente como las grandes
desviaciones estándar en las puntuaciones S calculadas, en comparación con los valores
correspondientes obtenidos mediante el análisis basado en cortes. Así, el conjunto de datos
binario experimental usado parece ser inadecuado para entrenar las CNN de cara a una supresión
de ruido mejorada. Basándonos en nuestros resultados, recomendamos explorar más a fondo las CNN
basadas en regresión, con un fuerte enfoque en optimizar el tamaño y la estructura del
conjunto de entrenamiento. Esto incluye, por ejemplo, estudiar sistemáticamente cómo el número
y la separación de distintas longitudes de onda de fotones afectan al rendimiento de regresión
del modelo a la hora de asociar un pulso con una longitud de onda dada. Nuestro marco de
simulación de pulsos de TES, publicado recientemente, ofrece oportunidades especialmente
buenas para la generación sistemática requerida de conjuntos de datos que se correspondan bien
con los datos experimentales. También queremos señalar que el uso de distintos modelos de ML de
forma no supervisada, como los autoencoders basados en redes neuronales, ha mostrado un gran
potencial para abordar tareas relacionadas con la supresión de fondo.

Si bien existen varios métodos potenciales de análisis posterior a la toma de datos que pueden
mejorar la significancia de detección del TES para el experimento ALPS II, sostenemos que
alcanzar el fondo ultra-bajo de 10⁻⁵ Hz limitado por la radiación de cuerpo negro requiere, en
última instancia, la implementación de métodos de supresión de fondo basados en hardware. Como
ya se sugirió en una referencia previa, la forma más sencilla de hacerlo es aplicar un filtro
óptico criogénico de banda estrecha delante del TES, lo que mejora efectivamente su resolución
energética. Actualmente estamos construyendo un banco óptico criogénico (*U-bench*) dentro de
nuestro refrigerador de dilución, que permitirá implementar dicho filtro como parte de nuestro
montaje TES.
