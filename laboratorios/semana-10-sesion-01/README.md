# Semana 10, Sesión 1: Entrenamiento y comparación de modelos I: línea base y ensamblajes

> Objetivo de la sesión: entrenar un modelo de línea base y un modelo de ensamblaje sobre los datos preparados de tu proyecto, y aplicar regularización cuando el modelo se sobreajusta, sin derivar la matemática del descenso de gradiente.

**Lectura previa de esta sesión:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

**Referencia de esta sesión:** [Ensemble methods (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/ensemble.html).

## Requisitos antes de esta sesión

Nada nuevo que instalar: todo lo de hoy está en scikit-learn, que ya usaste la sesión pasada. Ten a mano el script `pipeline_proyecto.py` de tu proyecto, de la Semana 9, Sesión 2.

Los laboratorios de hoy son notebooks: entrenar y comparar modelos es experimentar, y en un notebook vuelves a correr solo el modelo que cambiaste, sin reentrenar los demás. La preparación no se copia en el notebook: se importa del script, para que todos los modelos usen exactamente la misma.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es un ensamblaje, y en qué se diferencian bagging y boosting en la forma de combinar sus modelos?**

Un ensamblaje reúne varios modelos y combina sus predicciones para dar una sola respuesta.

En bagging, cada modelo se entrena por separado con una muestra de los datos de entrenamiento tomada con reemplazo. Todos aportan por igual. Para estimar una tarifa, por ejemplo, se promedian sus predicciones. En clasificación, se puede elegir la clase con más votos.

En boosting, los modelos se entrenan uno tras otro. Cada nuevo modelo intenta reducir los errores que todavía comete el conjunto. La predicción final se obtiene sumando los aportes de cada modelo según el peso que le asigna el algoritmo.

**¿Por qué un promedio de muchos árboles puede equivocarse menos que el mejor de esos árboles por separado?**

Porque los árboles pueden equivocarse en direcciones distintas. Si unos estiman una tarifa demasiado alta y otros demasiado baja, sus errores pueden compensarse al promediar. Cuando los árboles tienden a equivocarse de formas distintas, el promedio reduce la varianza y puede ser más preciso que el mejor árbol por separado.

Por ejemplo, si un viaje cuesta 30 USD y tres árboles predicen 26, 31 y 33 USD, el mejor árbol se equivoca por 1 USD, mientras que el promedio da exactamente 30 USD.

## Pregunta de apertura

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

La diferencia entre los errores sugiere sobreajuste (*overfitting*). Es probable que el modelo haya aprendido detalles propios de la muestra de entrenamiento, incluido parte del ruido. Eso explicaría por qué obtiene un error bajo con los datos que ya vio y por qué el error aumenta al evaluarlo con datos de prueba.

## Ejercicio 1: línea base, un árbol y un bosque

Notebook: [`starter/ejercicio1_linea_base_y_ensamblaje.ipynb`](./starter/ejercicio1_linea_base_y_ensamblaje.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), el mismo de la sesión pasada. La preparación de la Semana 9 está en [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py) y el notebook la importa. Ya trae una función `evaluar` que entrena cada modelo, mide el error absoluto medio en entrenamiento y en prueba, y lo registra en una tabla. Los 4 `TODO` son los modelos, cada uno en su celda. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** la línea base predice siempre la mediana de la tarifa. ¿Cuánto esperas que se equivoque en promedio? ¿Para qué sirve un modelo que no usa ninguna columna?

Espero que la línea base tenga un error relativamente alto porque asigna la misma tarifa a todos los viajes, la mediana del conjunto de entrenamiento. Su MAE nos servirá para comprobar si los modelos que toman en cuenta las características de cada viaje predicen mejor. Para obtener el valor exacto, hay que comparar sus predicciones con las tarifas reales del conjunto de prueba.

**Respuesta 2 (TODO 2):** un árbol sin límite puede seguir partiendo los datos hasta dejar un viaje por hoja. ¿Qué error esperas en entrenamiento, y qué esperas en prueba?

Espero que el error de entrenamiento sea cercano a cero. Sin límite de profundidad, el árbol puede seguir dividiendo los datos hasta ajustar casi cada viaje por separado. Si se sobreajusta a detalles propios de esa muestra, es probable que el error sea bastante mayor al predecir la tarifa de viajes nuevos.

**Respuesta 3 (TODO 3 y 4):** ¿qué esperas que pase con la brecha entre entrenamiento y prueba al limitar la profundidad? ¿Y con 200 árboles promediados?

Con una profundidad máxima de 8, espero que el árbol se ajuste menos a los detalles de la muestra. Frente al árbol sin límite, el error de entrenamiento podría subir un poco y el de prueba bajar, lo que reduciría la brecha entre ambos.

En el bosque de 200 árboles, espero predicciones más estables y un menor error de prueba. Al promediar las predicciones, parte de los errores individuales puede compensarse, lo que reduce la varianza. Aun así, el error de prueba podría seguir siendo mayor que el de entrenamiento.

**Lo que confirmó la tabla, TODO por TODO:**

```
linea base                   entrenamiento 13.1998   prueba 12.5308     0.05 s
arbol sin limite             entrenamiento  0.0029   prueba  1.7017     0.03 s
arbol max_depth=8            entrenamiento  1.0098   prueba  1.2728     0.02 s
bosque aleatorio             entrenamiento  0.4739   prueba  1.3016     1.23 s
	modelo	mae_entrenamiento	mae_prueba	brecha	segundos
0	linea base	13.1998	12.5308	-0.6690	0.053
1	arbol sin limite	0.0029	1.7017	1.6988	0.031
2	arbol max_depth=8	1.0098	1.2728	0.2630	0.016
3	bosque aleatorio	0.4739	1.3016	0.8276	1.225

```
## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(No se realizo en clase)_

**Tu razonamiento:**

_(No se realizo en clase)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(No se realizo en clase)_

## Ejercicio 2: regularizar una regresión que se sobreajusta

Solo o en pareja. Notebook: [`starter/ejercicio2_regularizacion.ipynb`](./starter/ejercicio2_regularizacion.ipynb), sobre el mismo `viajes_features.csv` y con la misma preparación importada. Mismo esqueleto del Ejercicio 1; `evaluar` acepta además `grado_interacciones=3`, que agrega como columnas todos los productos entre columnas hasta grado 3. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿cuántas columnas recibe la regresión con interacciones de grado 3, y cuántas filas de entrenamiento hay? ¿Qué tiene que ver esa comparación con el error en prueba que obtuviste?

Al generar términos e interacciones de hasta grado 3, la regresión quedó con 3275 columnas y 2380 observaciones de entrenamiento. Son 895 características más que filas, así que algunas columnas pueden expresarse como combinaciones lineales de otras. Con tantos términos, el modelo tiene margen para ajustarse a detalles propios de la muestra. Ese sobreajuste ayuda a explicar por qué el MAE fue de 0,8892 en entrenamiento y de 22,7273 en prueba.

**Respuesta 2:** ¿qué cambió entre `lineal grado 3` y `ridge grado 3` en el error de entrenamiento, y qué cambió en el de prueba? ¿Por qué Ridge empeora un poco en entrenamiento?

Con Ridge, el MAE de entrenamiento subió ligeramente de 0,8892 a 1,0272, mientras que el de prueba bajó de 22,7273 a 1,3209. La regularización L2 penaliza los coeficientes grandes, lo que ayuda a que el modelo sea menos sensible a los detalles de la muestra de entrenamiento. En este caso, el modelo predijo mejor en datos nuevos y la brecha entre ambos errores pasó de 21,8381 a aproximadamente 0,294.

**Respuesta 3:** ¿qué modelo quedó mejor en prueba? ¿Cuánto mejor que la línea base?

Gradient Boosting obtuvo el MAE más bajo en el conjunto de prueba, con 1,2750 USD frente a los 12,5308 USD de la línea base. En promedio, sus predicciones se desviaron 11,2558 USD menos de la tarifa real.

**Si terminas antes:** la brecha de la línea base es negativa (se equivoca menos en prueba que en entrenamiento). ¿Cómo puede pasar eso con un modelo que no aprende nada?

_(tu respuesta)_

## Ejercicio 3: los primeros modelos de tu proyecto

Usa tu pipeline de la Semana 9, Sesión 2, con la misma división de entrenamiento y prueba. Esta vez no hay plantilla: escribe el notebook tú.

### Entregable 1: `modelos_proyecto.ipynb`

Un notebook, en la misma carpeta que tu `pipeline_proyecto.py`, que importe de ahí la preparación y la división (`from pipeline_proyecto import cargar_y_dividir, construir_preparacion`) en vez de copiarlas, y que entrene:

- Una línea base. Elige la que corresponde a tu problema y justifícala abajo: `DummyRegressor` o `DummyClassifier`, o una regla del dominio (por ejemplo, "mañana igual que hoy" si predices una serie en el tiempo).
- Un modelo lineal (`Ridge` si es regresión, `LogisticRegression` si es clasificación), con la regularización que haga falta.
- Un ensamblaje (`RandomForestRegressor`, `GradientBoostingRegressor` o sus versiones `Classifier`).

### Entregable 2: `resultados_proyecto.csv`

Una fila por modelo, con la métrica de tu proyecto en entrenamiento y en prueba, la brecha y los segundos de entrenamiento, escrita por el notebook. Antes de hacer commit, reinicia el kernel y corre todo: la tabla tiene que salir de una corrida completa, no de celdas corridas en momentos distintos.

### Entregable 3: respuestas

**¿Cuál es tu línea base, y por qué esa y no otra?**

linea base               entrenamiento 0.5000   prueba 0.5000   F1 prueba 0.0000   precisión 0.0000   recall 0.0000

**¿Alguno de tus modelos se sobreajusta? Muestra la evidencia con números de tu tabla.**

No aparentan sobreajuste dado que los metaparametros de los modelos tienen las caracteristicas suficientes para evitarlo como se ve en la tabla  
modelo  balanced_acc_entrenamiento  balanced_acc_prueba  \
0           linea base                      0.5000               0.5000   
1  regresion logistica                      0.6805               0.6700   
2    gradient boosting                      0.7069               0.6985   

   brecha  f1_entrenamiento  f1_prueba  precision_prueba  recall_prueba  \
0  0.0000            0.0000     0.0000            0.0000         0.0000   
1  0.0105            0.3666     0.3618            0.2488         0.6628   
2  0.0084            0.4008     0.3968            0.2807         0.6766   

   segundos  
0     3.269  
1    11.817  
2     5.184  
**¿Qué regularización aplicaste (o por qué no hizo falta), y qué cambió en la tabla?**

No hizo falta la regularización en estos datos en especifico

**¿Cuánto mejora tu mejor modelo a la línea base?**

Gradient Boosting realiza una mejora signifactiva con respecto al modelo de linea base tal como se ve en la tabla anterior

## Antes de la próxima sesión

**Lectura:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?

Probaría las tres opciones con los mismos viajes y solo con los datos que la app conoce al momento de cotizar. Además del error, mediría lo siguiente.
- Tiempo de respuesta. Cuánto pasa desde que el usuario pide la cotización hasta que ve la tarifa. Miraría el percentil 95 en hora pico para saber cuánto esperan los usuarios cuando llegan muchas solicitudes a la vez.
- Costo de operación. Cuánto cuesta atender mil cotizaciones, ya sea pagando infraestructura propia o llamadas a una API. También contaría el costo de entrenar y actualizar cada opción. 
- Confiabilidad. Qué porcentaje de solicitudes falla o devuelve una tarifa inválida, y cuánto cambia el precio al repetir exactamente el mismo viaje. En el caso del LLM, comprobaría cuántas veces devuelve un número que la app puede usar directamente.
- Facilidad de revisión. Qué tan fácil es averiguar por qué el modelo dio cierta tarifa y cuánto trabajo toma actualizarlo si cambian las reglas de cobro
