# Semana 10, Sesión 2: Entrenamiento y comparación de modelos II: ¿ensamblaje, red neuronal simple o un LLM?

> Objetivo de la sesión: comparar, sobre el problema de tu proyecto, un modelo de ensamblaje, una red neuronal simple entrenada con una librería de alto nivel y un LLM usado vía prompting, y decidir cuál conviene según desempeño, costo y explicabilidad.

**Lectura previa de esta sesión:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

**Referencia de esta sesión:** [Neural network models, supervised (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/neural_networks_supervised.html).

## Requisitos antes de esta sesión

- Nada nuevo que instalar: la red neuronal es `MLPRegressor`, de scikit-learn.
- Acceso a un LLM de chat (ChatGPT, Claude, Gemini u otro; la versión gratuita alcanza), para el Ejercicio 2.
- La tabla de resultados de tu proyecto de la sesión pasada, y tu `pipeline_proyecto.py`.

Como la sesión pasada, los laboratorios son notebooks que importan la preparación de un script (`preparacion_taxis.py` en los Ejercicios 1 y 2, tu `pipeline_proyecto.py` en el 3).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿para qué tipo de datos y de problema conviene el aprendizaje automático clásico, y para cuál un LLM?**

El aprendizaje automático clásico conviene cuando los datos están organizados en una tabla y el objetivo está bien definido, como estimar un valor o predecir una categoría. En la app de taxis, usaríamos un historial con la distancia, las zonas y la tarifa real de cada viaje para entrenar un modelo que estime cuánto costará un trayecto nuevo.
Un LLM conviene cuando la entrada principal es texto libre y la tarea exige interpretar el contexto o generar una respuesta en lenguaje natural. En esa misma app, podría entender una consulta escrita por un pasajero o resumir un reclamo.

**El artículo compara las dos opciones en datos, costo y explicabilidad. ¿Cuál de esas tres diferencias pesa más para tu proyecto?**

Para nuestro proyecto pesa más el tipo de datos. Tenemos un historial de valoraciones con variables como la edad, los minutos jugados y el valor de mercado. Cada registro tiene una etiqueta que indica si el valor del jugador cayó al menos un 40 % aproximadamente un año después.
Eso encaja con el caso que plantea el artículo para el aprendizaje automático clásico. Con datos tabulares y un resultado bien definido, podemos entrenar un clasificador que estime la probabilidad de caída usando la información disponible en la fecha de valoración.

## Pregunta de apertura

Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?

Probaría las tres opciones con los mismos viajes y con la información disponible al pedir el taxi. Mediría cuánto tarda la app en mostrar la tarifa cuando llegan muchas solicitudes a la vez y cuánto cuesta atender mil cotizaciones, ya sea con un servidor propio o mediante una API.

También mediría cuántas solicitudes devuelven una tarifa utilizable. Repetiría la misma consulta para ver si cambia el monto y probaría qué ocurre si falta la distancia o aparece una zona nueva. En el caso del LLM, contaría cuántas veces devuelve texto en vez del número que espera la app. También revisaría cuánto trabajo toma actualizar cada opción si cambian las reglas de cobro.

Si los errores son parecidos, elegiría la opción de menor costo que responda a tiempo y entregue cotizaciones consistentes.

## Ejercicio 1: una red neuronal frente al ensamblaje

Notebook: [`starter/ejercicio1_red_neuronal.ipynb`](./starter/ejercicio1_red_neuronal.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv). Ya entrena el gradient boosting de la sesión pasada con la misma preparación y la misma división, importadas de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Los 3 `TODO` son la red neuronal, cuántos parámetros aprendió y qué columnas usa más el ensamblaje. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** sin resolver, la red sale peor que el ensamblaje y aparece una advertencia `ConvergenceWarning`. ¿Qué crees que significa? ¿Qué esperas al dejarla entrenar hasta 1000 iteraciones?

La advertencia `ConvergenceWarning` indica que la red agotó las iteraciones permitidas antes de alcanzar el criterio de convergencia. Subir el límite a 1000 le daría más margen para ajustar sus pesos y podría reducir el error, aunque probablemente aumente el tiempo de entrenamiento. Para saber si la red supera al ensamblaje, compararía el error de ambos en el mismo conjunto de prueba.

**Respuesta 2 (TODO 2):** una capa oculta de 64 neuronas recibe las 25 columnas preparadas y entrega una tarifa. ¿Cuántos números tiene que aprender?

Cada una de las 64 neuronas de la capa oculta tiene 25 pesos, uno por cada entrada, y un sesgo. La neurona de salida tiene un peso por cada neurona oculta y un sesgo propio. En total, la red aprende \((25 \times 64) + 64 + 64 + 1 = 1729\) parámetros.

**Respuesta 3 (TODO 3):** ¿qué columna esperas que el ensamblaje use más? Si la app le muestra al conductor por qué la tarifa estimada es 70 dólares, ¿cuál de los dos modelos te permite responder?

Esperaría que la distancia fuera la variable más importante, porque la tarifa suele aumentar con los kilómetros recorridos. Entre los dos modelos, el ensamblaje me facilitaría ver qué variables influyen más en las predicciones en general. Para entender por qué estimó 70 USD para un viaje concreto, revisaría cómo influyeron los datos de ese trayecto en la cotización.

**Lo que confirmó la salida, TODO por TODO:**

_(anota el error y el tiempo de cada modelo, los parámetros de la red y las 3 columnas más importantes)_

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

No se realizo en clase

**Tu razonamiento:**

No se realizo en clase

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

No se realizo en clase

## Ejercicio 2: tres soluciones sobre los mismos 20 viajes

Solo o en pareja. Notebook: [`starter/ejercicio2_tres_soluciones.ipynb`](./starter/ejercicio2_tres_soluciones.ipynb), sobre el mismo `viajes_features.csv`. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación.

1. Completa los `TODO` 1 a 3 y corre las celdas hasta la que escribe `prompt_llm.txt`: 30 viajes con su tarifa como ejemplos y 20 viajes sin tarifa.
2. Copia `prompt_llm.txt` completo en un LLM de chat. Guarda los 20 números que responda, uno por línea, en `respuestas_llm.txt`, en la carpeta `starter`.
3. Completa los pasos 4 y 5 y corre sus celdas y la de la comprobación hasta que todas digan `OK`. Los modelos ya están entrenados en el kernel: no hace falta volver a correr las celdas de arriba. Para el paso 5, busca el precio por millón de tokens de entrada del modelo que usaste en la página de precios de su proveedor.

**Respuesta 1:** ¿qué LLM usaste? Completa la tabla con los números de tu corrida.
Se utilizó ChatGPT como LLM, el modelo fue GPT-Sol6.1. con un unico intento
| | Error en los 20 viajes | Costo de entrenar | Costo de 10 000 viajes al mes | ¿Puedes explicar una predicción? |
|---|---|---|---|---|
| Gradient boosting | 0.8957 | 2min45seg | No medido | Si se puede explicar|
| Red neuronal | 0.9637 | 0.2seg | No medido|  No se puede explicar |
| LLM |0.995 | No medido | 14.51| No es posible |

**Respuesta 2:** corre el mismo prompt otra vez, en una conversación nueva. ¿Te dio los mismos 20 números? ¿Qué problema le trae eso a una app que le cobra al pasajero?

No me da los mismo tiene algun bias aleatorio que cambia la respuestas y genera problemas de consistencia para una app de esas caracteristicas

**Respuesta 3:** busca en tus 20 respuestas la peor predicción del LLM. ¿Qué tiene de particular ese viaje? ¿Lo habría aprendido el ensamblaje con las 2380 filas de entrenamiento?

Es la respuesta 7 tiene un error signifcativo probablmente no haya tenido todos los parametros que un ensamblaje si podria captar

**Si terminas antes:** el error en los 20 viajes de muestra no es el mismo que en los 595 de prueba. ¿Por qué no se mide el LLM sobre los 595, y qué tan confiable es una comparación sobre 20?

Por el costo que representaria procesar todos los datos con LLM , aunque una prediccion solo entre los 20 de muestra resulta poco fiable

## Ejercicio 3: ¿qué solución conviene para tu proyecto?

Usa tu pipeline y la tabla de resultados de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: `comparar_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que importe de ahí tu preparación y tu división, y entrene el mejor ensamblaje de la sesión pasada y una red neuronal simple (`MLPRegressor` o `MLPClassifier`), y registre para cada uno la métrica de prueba, los segundos de entrenamiento y, para la red, la cantidad de parámetros.

### Entregable 2: la prueba del LLM

Elige 10 filas de tu conjunto de prueba y escribe un prompt con algunas filas de entrenamiento como ejemplos, como el de `prompt_llm.txt`. Pásalo a un LLM y registra su métrica sobre esas 10 filas, junto con la de tus dos modelos sobre las mismas 10. Si tu problema no se puede plantear así (por ejemplo, porque cada predicción necesita una historia larga), explica por qué; eso también es una respuesta.

### Entregable 3: la decisión

Una tabla con las tres opciones (métrica, costo, explicabilidad) y un párrafo que diga cuál usarías en tu proyecto y por qué, con los números de tu tabla.

_(tu tabla)_

_(tu decisión)_

## Antes de la próxima sesión

**Lectura:** ["Version Controlling in Practice: Data, ML Model, and Code"](https://towardsdatascience.com/version-controlling-in-practice-data-ml-model-and-code-e13c518067dc/), Towards Data Science.

Dos compañeros reportan errores distintos para "el mismo" gradient boosting sobre los mismos datos de taxis. ¿Qué tendrías que saber de cada corrida para descubrir por qué no coinciden?

_(tu respuesta)_
