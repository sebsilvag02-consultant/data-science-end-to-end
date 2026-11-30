# Semana 11, Sesión 2: Esquemas de validación y evaluación de modelos

> Objetivo de la sesión: seleccionar un esquema de validación adecuado al contexto de los datos de tu proyecto (aleatorio, temporal, por grupo) y elegir la métrica de evaluación correcta según el costo relativo de cada tipo de error.

**Lectura previa de esta sesión:** ["How Metrics (and LLMs) Can Trick You: A Field Guide to Paradoxes"](https://towardsdatascience.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/), Towards Data Science.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen, capítulo 6 (desarrollo y evaluación de modelos offline).

## Requisitos antes de esta sesión

Nada nuevo que instalar: todo lo de hoy está en scikit-learn. Ten a mano tu `pipeline_proyecto.py` y el modelo final que elegiste la sesión pasada. Los laboratorios de hoy son notebooks, como los de la Semana 10 y la sesión pasada.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la paradoja de la exactitud (accuracy paradox)? ¿Qué métricas recomienda en su lugar?**

La paradoja aparece cuando un modelo logra una exactitud alta al acertar casi siempre la clase mayoritaria. Para valorar la clase minoritaria propone precisión, recall y F1. También menciona PR-AUC para evaluar distintos umbrales.

**El artículo cita la ley de Goodhart: "cuando una medida se convierte en objetivo, deja de ser una buena medida". ¿Qué ejemplo da, y qué tiene que ver con elegir un modelo por una sola métrica?**

El artículo describe un equipo que alargó las introducciones y añadió relleno a sus videos para elevar el tiempo de sesión. El indicador subió y la experiencia empeoró. Elegir solo por exactitud puede premiar al modelo que acierta la mayoría y deja pasar los fraudes.

## Pregunta de apertura

La sesión pasada elegiste el modelo con menor error sobre los 595 viajes de prueba. ¿Cuánto cambiaría ese error si la división hubiera sido otra? ¿Lo viste en algún lado del registro?

En el registro anterior, el MAE de gradient boosting fue **1,2754 USD** con la semilla 42 y **1,1867 USD** con la 7, una diferencia aproximada de **0,0886 USD**.

## Ejercicio 1: tres formas de validar el mismo modelo

Notebook: [`starter/ejercicio1_validacion.ipynb`](./starter/ejercicio1_validacion.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), con la preparación de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Ya trae una función `evaluar` que corre una validación cruzada con el esquema que le pases y guarda el error de cada pliegue. Los 4 `TODO` son tres esquemas de validación y dos métricas. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** con una sola división, el gradient boosting dio 1.2754 y el bosque 1.3016. Con 5 pliegues al azar, ¿esperas que los cinco errores del gradient boosting sean parecidos entre sí? ¿Cuánto esperas que varíen?

Espero errores parecidos. Con cinco folds mezclados y semilla 42, gradient boosting dio un promedio de **1,2288 USD**, una desviación de **0,0361 USD** y errores entre **1,16 y 1,28 USD**. El bosque obtuvo **1,2880 USD** de media, **0,0291 USD** de desviación y **1,34 USD** en el peor pliegue.

**Respuesta 2 (TODO 2):** en la validación temporal, cada pliegue entrena con los viajes anteriores y valida con los siguientes. ¿Esperas un error mayor o menor que con pliegues al azar? ¿Por qué?

error mayor porque en producción se predicen viajes posteriores y el entrenamiento temporal cuenta con menos datos en los primeros pliegues.

**Respuesta 3 (TODO 3):** en la validación por zona, ninguna zona de origen aparece a la vez en entrenamiento y en validación. ¿Qué pliegue crees que va a tener el peor error?

Esperaba que el pliegue con el aeropuerto fuera el más difícil por sus patrones de viaje

**Respuesta 4 (TODO 4):** la app muestra una tarifa estimada antes del viaje, y el pasajero reclama si la real sale más de 20% por encima. ¿Qué métrica dice mejor cuántos reclamos va a haber: el MAE, el RMSE, o el porcentaje de viajes subestimados en más de 20%?

El porcentaje de viajes cuya tarifa real supera en más del 20 % la estimada coincide con la regla de reclamo. En la prueba fueron **26 de 595 viajes (4,37 %)**.

**Lo que confirmó la tabla, esquema por esquema:**

_(anota el promedio, la desviación y el peor pliegue de cada esquema)_

## Durante los ConcepTests

**ConcepTest 1. Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO

**Tu razonamiento:**

NO SE REALIZO

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO

**ConcepTest 2. Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO

**Tu razonamiento:**

NO SE REALIZO

## Ejercicio 2: el 95% que no detecta nada

Solo o en pareja. Notebook: [`starter/ejercicio2_fraude_y_umbral.ipynb`](./starter/ejercicio2_fraude_y_umbral.ipynb), sobre [`starter/pagos_taxi.csv`](./starter/pagos_taxi.csv): 6000 pagos de la app de taxis, de los que unos 300 resultaron fraudulentos. Mismo esqueleto del Ejercicio 1, con un problema de clasificación. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿qué accuracy tiene la línea base que nunca predice fraude? ¿Y qué recall?

La línea base obtuvo **95,08 % de accuracy** y **0 % de recall**. Clasificó todos los pagos como legítimos y omitió los 295 fraudes.

**Respuesta 2:** ¿cuánto mejora la accuracy del gradient boosting sobre la línea base, y cuánto mejora el recall? ¿Cuál de los dos números describe mejor lo que gana la empresa?

Gradient boosting pasó de **95,08 % a 97,12 %** de accuracy, una mejora de **2,04 puntos porcentuales**, y de **0 % a 46,10 %** de recall, una mejora de **46,10 puntos**. El recall refleja mejor el beneficio directo para la empresa porque mide qué proporción de los fraudes reales detectó.

**Respuesta 3:** con el umbral 0.5, ¿cuántos fraudes deja pasar el gradient boosting? ¿Qué umbral eligió el paso 5, y cuántos fraudes y falsas alarmas tiene con ese umbral?

Con umbral **0,5** dejó pasar **159 fraudes**. El paso 5 eligió **0,10**. Con ese umbral detectó **173 fraudes**, dejó pasar **122** y generó **222 falsas alarmas**, con un costo total de **5.546 USD**.

**Si terminas antes:** si la revisión manual de una falsa alarma costara 20 dólares en vez de 3, ¿el umbral elegido sube o baja? Cambia la constante y comprueba.

Al recalcular con un costo de **20 USD** por falsa alarma y **40 USD** por fraude omitido, el mejor umbral entre los probados subió de **0,10 a 0,50**. Con 14 falsas alarmas y 159 fraudes omitidos, el costo total fue **6.640 USD**.

## Ejercicio 3: la validación y la métrica de tu proyecto

Usa tu `pipeline_proyecto.py` y el modelo final de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: `validacion_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que evalúe tu modelo final (y el segundo mejor) con validación cruzada, con dos esquemas: el que corresponde a tus datos (temporal si predices el futuro, por grupo si la misma entidad aparece muchas veces, estratificado si clasificas una clase poco frecuente) y uno al azar, para comparar. El notebook guarda una tabla con el promedio, la desviación y cada pliegue.

### Entregable 2: la métrica del negocio

Escribe qué error es más caro en tu proyecto (sobreestimar o subestimar, un falso positivo o un falso negativo) y cuánto, aunque sea aproximado. Calcula en el mismo notebook una métrica que refleje ese costo, además de la métrica que venías usando.

### Entregable 3: respuestas

**¿Qué esquema de validación corresponde a tu proyecto, y por qué?**

Corresponde la validación **temporal**, porque en Transfermarkt hay que puntuar valoraciones futuras con información disponible hasta ese momento.

**¿Cambió la conclusión entre el esquema al azar y el tuyo? Muestra los números.**

El orden se mantuvo. En la validación temporal, gradient boosting obtuvo **0,6882** de balanced accuracy y la regresión logística **0,6655**. Al azar, las cifras fueron **0,7021** y **0,6802**, respectivamente.

**¿La diferencia entre tu modelo final y el segundo es mayor que la variación entre pliegues? ¿Sigues eligiendo el mismo?**

Sí. La ventaja media temporal de **0,0227** superó las desviaciones entre pliegues de **0,0073** para gradient boosting y **0,0063** para la regresión. También superó la desviación de las diferencias emparejadas, **0,0085**. Mantendría gradient boosting porque ganó en los cuatro pliegues temporales y tuvo el menor costo estimado.

**¿Qué métrica del negocio elegiste, y qué dice que no decía la anterior?**

Elegí el **costo estimado por 1.000 valoraciones**, con supuestos de **10.000 EUR por depreciación omitida** y **2.000 EUR por revisión innecesaria**. La media temporal fue **959.726 EUR** para gradient boosting y **1.056.752 EUR** para la regresión. La balanced accuracy pondera ambas clases por igual. El costo incorpora cuánto pesa cada error para el equipo de fichajes.

## Antes de la próxima sesión

**Lectura:** ["MLOps: Batch vs Online ML Systems"](https://medium.com/mlops-republic/mlops-batch-vs-online-ml-system-cbacee834837), MLOps Republic.

La app de taxis usa dos modelos: uno estima la tarifa antes de pedir el viaje, otro decide si un pago es fraude. ¿Alguno de los dos se podría calcular una vez por noche para todos los casos posibles? ¿Cuál tiene que responder en el momento, y en cuánto tiempo?

Podría precalcular de noche las tarifas de viajes reservados o combinaciones conocidas de origen, destino y horario. Una ruta nueva necesita cotización al solicitarla. El fraude debe evaluarse al llegar cada pago y antes de aprobarlo, con los datos de esa operación. Propondría un objetivo inicial de unos **200 ms** para decidir sobre el pago.
