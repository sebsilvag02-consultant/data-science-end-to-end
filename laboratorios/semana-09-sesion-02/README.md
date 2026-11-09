# Semana 9, Sesión 2: Pipeline reproducible de features

> Objetivo de la sesión: construir un pipeline de transformación reproducible con scikit-learn (imputación, codificación, escalado) para el dataset de tu proyecto, que evite la fuga de información entre entrenamiento y validación.

**Lectura previa de esta sesión:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

**Referencia de esta sesión:** [Pipelines and composite estimators (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/compose.html).

## Requisitos antes de esta sesión

scikit-learn ya viene en el Codespace. En tu laptop, instálalo con `pip install -r requirements.txt` desde la raíz del repositorio. Verifica con:

```
python3 -c "import sklearn; print(sklearn.__version__)"
```

Este laboratorio usa `sparse_output=False` en `OneHotEncoder`, disponible desde scikit-learn 1.2. El `requirements.txt` del repositorio ya fija una versión posterior.

Ten a mano tu notebook de features de la sesión pasada. Los tres ejercicios de hoy son scripts, no notebooks: un pipeline de preparación es código de producción, que tiene que correr igual cada vez y que otros archivos importan. En el Ejercicio 3, la preparación de tu proyecto pasa del notebook donde la probaste a ese script.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la fuga de información, y por qué un modelo con fuga puede verse excelente en la evaluación y fallar en producción?**

_(La fuga de información ocurre cuando usamos datos reservados para la prueba al preparar o entrenar el modelo, o cuando incluimos como predictor un dato que solo se conocerá después del momento de predecir. La evaluación puede verse excelente porque el modelo se beneficia de información sobre los casos de prueba o sobre sus respuestas. En producción, al enfrentarse a casos nuevos sin esa ventaja, su rendimiento puede caer.)_

**El artículo describe varias formas en que se produce una fuga. ¿Cuál de ellas viste la sesión pasada con la duración del viaje?**

_(Vimos una fuga por usar información futura, del tipo que el artículo llama target leakage. Queríamos estimar la tarifa al solicitar el taxi, pero la duración real solo se conoce al terminar el viaje. Si la usamos como predictor, el modelo se evalúa con un dato que todavía no tendría al cotizar un viaje.)_

## Pregunta de apertura

Para escalar la distancia, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

_(Primero separaría los viajes en entrenamiento y prueba. Calcularía la media y la desviación estándar de la distancia con los viajes de entrenamiento y usaría esos mismos valores para escalar ambos conjuntos. Si incluyera todos los viajes en el cálculo, los de prueba influirían en cómo se preparan los datos de entrenamiento. Eso sería una fuga de información, incluso si la métrica final apenas cambia.)_

## Ejercicio 1: encontrar y corregir la fuga

Archivo: [`starter/ejercicio1_fuga.py`](./starter/ejercicio1_fuga.py), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv): los viajes de taxi con las features de la sesión pasada, sin los errores confirmados, y con la distancia 0 y los 0 pasajeros marcados como faltantes. La primera parte del script es el código de un compañero: imputa y escala la distancia y los pasajeros con todo el dataset, después divide en entrenamiento y prueba, y entrena una regresión lineal. La segunda parte es la versión correcta, con 3 `TODO`. Córrelo una vez antes de tocar nada:

```
cd laboratorios/semana-09-sesion-02/starter
python3 ejercicio1_fuga.py
```

**Respuesta 1, antes de ver la solución:** en la versión del compañero, ¿en qué línea entra el conjunto de prueba al entrenamiento? ¿Qué número de la salida lo delata?

La fuga se produce en X_preparado = escalador.fit_transform(imputador.fit_transform(X)). Esa línea ajusta el imputador y el escalador con todo X antes de separar los conjuntos de entrenamiento y prueba. El conteo de filas lo delata. El escalador se ajustó con 14 875 filas, aunque solo 11 900 pertenecían al conjunto de entrenamiento.

**Respuesta 2 (TODO 1 y 3):** sin resolver, la versión correcta dice que tiene 2975 filas de prueba. ¿Qué está midiendo ese error, si prueba y entrenamiento son las mismas filas?

Es un error en el entrenamiento aunque diga pruebas este error no demuestra y tampoco permite inferir como se portara el modelo con datos nuevos.

**Respuesta 3:** ¿cuánto esperas que cambie el error absoluto medio en prueba al corregir la fuga? Si casi no cambia, ¿significa que no había fuga?

Puede que el error abosluto cambie poco debido a que los datos pueden mantener cierta consistencia entre si pero que el cambio sea bajo no implica que no haya daka leakeage porque al preparar los datos en conjunto aqui se puede fugar información entre datasets.

**Lo que confirmó la salida, TODO por TODO:**

```
Version del companero
Filas que vio el escalador: 2975
Media de distancia usada para escalar: 8.5034
Error absoluto medio en prueba: 2.5375

Version correcta
El pipeline todavia no escala
Filas de prueba: 595
Error absoluto medio en prueba: 2.5373
```

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(No se realizo en clase)_

**Tu razonamiento:**

_(No se realizo en clase)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(No se realizo en clase)_

## Ejercicio 2: el pipeline completo

Solo o en pareja. Archivo: [`starter/ejercicio2_pipeline.py`](./starter/ejercicio2_pipeline.py), sobre el mismo `viajes_features.csv`. Completa los 5 `TODO`: división, `ColumnTransformer` con tres grupos de columnas, `fit` solo con entrenamiento, verificación de las medianas, y un viaje desde una zona que el entrenamiento nunca vio. Al final, el script imprime una comprobación por TODO: complétalos hasta que todas digan `OK`.

```
python3 ejercicio2_pipeline.py
Columnas despues de preparar: 25
Medianas aprendidas: [6.94 1.  ]
Medianas entrenamiento: [6.94 1.  ]

Comprobacion
TODO 1: OK
TODO 2: OK
TODO 3: OK
TODO 4: OK
TODO 5: OK
```

**Respuesta 1:** ¿cuántas columnas quedan después de preparar los datos? Explica de dónde sale ese número a partir de los tres grupos de columnas.

Después del preprocesamiento quedan 25 columnas. En las dos numéricas, distancia_km y pasajeros, se completan los valores faltantes y luego se aplica el escalado. Las tres variables categóricas se convierten en 18 columnas binarias mediante one-hot encoding. Las otras cinco columnas ya estaban listas y pasan directamente al resultado.

**Respuesta 2:** ¿las medianas que aprendió el imputador coinciden con las de entrenamiento o con las de todo el dataset? ¿Qué demuestra eso?

Las medianas que guardó el imputador coinciden con las del conjunto de entrenamiento. Son 6,94 km para la distancia y 1 para el número de pasajeros. En el conjunto completo, la mediana de la distancia es de 6,93 km. Esa diferencia muestra que, para completar las distancias faltantes, se usó la mediana del entrenamiento y se evitó que los datos de prueba influyeran en ese cálculo.

**Respuesta 3:** ¿qué le pasa al viaje desde el Bronx? ¿Qué habría pasado con `pd.get_dummies` aplicado por separado a ese viaje?

El pipeline procesa el viaje sin errores. Como `Bronx` es una zona de origen nueva, conserva las columnas del entrenamiento y deja todos los indicadores de origen en cero. Si aplicáramos `pd.get_dummies` solo a ese viaje, se crearía una columna para `Bronx` y faltarían las de las otras zonas. El resultado tendría una estructura distinta de la que espera el modelo.

## Ejercicio 3: el pipeline de tu proyecto, como script

Copia la plantilla [`plantilla-pipeline/pipeline_proyecto.py`](./plantilla-pipeline/pipeline_proyecto.py) a `psets/proyecto/modelado/`, al lado de tu notebook de features. Desde la próxima sesión, tus notebooks de modelos importan este archivo en vez de copiar su código:

```python
from pipeline_proyecto import cargar_y_dividir, construir_preparacion

```

### Paso 1: pasa tus features a `agregar_features` (5 minutos)

Copia de tu notebook de la sesión pasada solo las líneas que construyen tus 2 features, dentro de la función `agregar_features`. Sin gráficos, sin `print` y sin las celdas que usaste para probar ideas: esas se quedan en el notebook, como evidencia de por qué elegiste cada feature.

### Paso 2: clasifica tus columnas (5 minutos)

Escribe qué columnas son numéricas, cuáles categóricas y cuáles ya están listas, y cuál es el objetivo. Deja fuera toda columna que no exista al momento de predecir.
```
NUMERICAS = ["EDAD_ANIOS",
    "HEIGHT_IN_CM",
    "MARKET_VALUE_IN_EUR",
    "VALOR_PREVIO_12M_EUR",
    "VARIACION_PREVIA_12M_PCT",
    "DESFASE_PREVIO_12M_DIAS",
    "PARTIDOS_180D",
    "MINUTES_PLAYED_180D",
    "GOALS_180D",
    "ASSISTS_180D",
    "PARTIDOS_365D",
    "MINUTES_PLAYED_365D",
    "GOALS_365D",
    "ASSISTS_365D",
    ]
CATEGORICAS = ["FOOT",
    "POSITION",
    "SUB_POSITION",
    "COMPETITION_ID",
    ]
```
### Paso 3: decide cómo dividir (5 minutos)

¿Tu modelo predice el futuro a partir de filas con fecha? Si sí, divide por fecha dentro de `cargar_y_dividir`; si no, al azar. Justifica.

Dividimos los datos por fecha para evaluar el modelo como se usaría en la práctica, con valoraciones históricas para predecir caídas futuras. Fijamos el corte en el 9 de febrero de 2023, cerca del percentil 80 de las fechas de valoración. Los registros de ese día en adelante formaron el conjunto de prueba.

Dejamos fuera del entrenamiento las valoraciones de los 430 días previos al corte. La etiqueta de depreciación se calcula comparando la valoración inicial con otra de unos 12 meses después, con un margen de 65 días en ambos sentidos. Con esa separación, las valoraciones necesarias para calcular las etiquetas de entrenamiento ya estaban disponibles al comenzar el período de prueba.

### Paso 4: corre el script (10 minutos)

Desde una terminal, en `psets/proyecto/modelado/`:

```
python3 pipeline_proyecto.py
```

Si corre de principio a fin en una terminal nueva, sin el notebook abierto, otro código ya lo puede importar. Anota la forma de los conjuntos de entrenamiento y prueba ya preparados, y la lista de columnas que produce.
```
_COMPETITION_ID_RSK1', 'categoricas__COMPETITION_ID_RU1', 'categoricas__COMPETITION_ID_SA1', 'categoricas__COMPETITION_ID_SC1', 'categoricas__COMPETITION_ID_SE1', 'categoricas__COMPETITION_ID_SER1', 'categoricas__COMPETITION_ID_TR1', 'categoricas__COMPETITION_ID_TS1', 'categoricas__COMPETITION_ID_UKR1', 'ya_listas__mayor_a_30', 'ya_listas__TIENE_PARTIDOS_180D', 'ya_listas__TIENE_PARTIDOS_365D', 'ya_listas__minutos_menor_promedio']
```
## Antes de la próxima sesión

**Lectura:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

Esa brecha sugiere sobreajuste (overfitting). El modelo aprendió detalles propios de los viajes de entrenamiento, incluido el ruido, y por eso comete más errores al estimar la tarifa de viajes nuevos. 
Las predicciones del modelo son sensibles a qué viajes quedaron en el conjunto de entrenamiento.
