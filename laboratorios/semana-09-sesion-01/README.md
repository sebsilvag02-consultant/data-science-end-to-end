# Semana 9, Sesión 1: Ingeniería de características: principios aplicados

> Objetivo de la sesión: explicar por qué una misma variable cruda puede necesitar codificaciones distintas según el modelo que la consuma, y diseñar al menos dos features derivadas para el dataset de tu proyecto.

**Lectura previa de esta sesión:** ["Feature Engineering that Makes Business Sense"](https://towardsdatascience.com/feature-engineering-that-makes-business-sense-419b9403236e/), Towards Data Science.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen (O'Reilly, 2022), Capítulo 5: Feature Engineering.

## Requisitos antes de esta sesión

pandas y matplotlib, de la sesión pasada. numpy se instala junto con pandas; verifica con:

```
python3 -c "import numpy; print(numpy.__version__)"
```

Ten a mano tu notebook de exploración de la Semana 8, Sesión 2: las features de hoy salen de tus 3 hallazgos.

Los laboratorios de hoy siguen siendo notebooks: diseñar una feature es probar varias ideas y mirar cuál aporta. La próxima sesión, las features que se queden pasan a un script, que es lo que corre en producción.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué diferencia a una feature que tiene sentido de negocio de una que solo mejora una métrica?**

_Una feature tiene sentido de negocio cuando el equipo puede explicar qué comportamiento mide y por qué importa para la predicción. Que suba una métrica solo indica que el modelo rindió mejor en la evaluación. En el ejemplo del artículo, dos clientes hicieron cinco compras en línea. Para uno, esas compras fueron el 5 % del total. Para el otro, fueron el 100 %. El porcentaje muestra cuánto usa cada cliente el canal en línea en relación con sus compras totales, algo que el conteo por sí solo oculta._

**Elige uno de los ejemplos del artículo: ¿qué conocimiento del negocio traduce a una columna, y cómo?**

En el ejemplo de las compras en línea, lo que le interesa al negocio es saber qué parte de las compras de cada cliente pasa por el canal digital. Eso se traduce en una columna llamada porcentaje_compras_en_linea, que se calcula dividiendo las compras en línea entre el total de compras del cliente en el mismo período y multiplicando por 100. Así, cinco compras en línea representan un 5 % para quien hizo cien compras y un 100 % para quien hizo cinco.

## Pregunta de apertura

La exploración encontró dos patrones que no existen como columnas: la tarifa fija entre JFK y Manhattan, y viajes que cuestan más por kilómetro a ciertas horas. El modelo solo ve columnas. ¿Cómo le das esa información?

Crearía dos columnas. es_tarifa_fija vale 1 si el viaje va de JFK a Manhattan o viceversa, y 0 en los demás casos. es_hora_pico vale 1 si el viaje empieza en una de las franjas en las que la exploración detectó un mayor costo por kilómetro, y 0 en el resto.

## Ejercicio 1: features de fecha y hora

Notebook: [`starter/ejercicio1_features_tiempo.ipynb`](./starter/ejercicio1_features_tiempo.ipynb), sobre [`starter/viajes_taxi.csv`](./starter/viajes_taxi.csv), el mismo dataset de la sesión pasada. Ya quita los errores confirmados, convierte `fecha_hora_inicio` y compara la tarifa por kilómetro según la hora pico; faltan 4 `TODO`: hora, día de la semana, fin de semana, hora pico y la hora como ciclo. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 4), antes de ver la solución:** si dejas la hora como un número del 0 al 23, ¿qué tan lejos queda la hora 23 de la hora 0 para un modelo que mide distancias entre números? ¿Y en el reloj?

_(quedarian a 23 unidades de distancia mientras que en el reloj esta a tan solo una hora de distancia)_

**Respuesta 2 (TODO 3):** sin el TODO 3, el Paso 4 muestra un solo grupo. Con la hora pico construida, ¿esperas que la tarifa por kilómetro sea más alta o más baja en hora pico? ¿Por qué, si la tarifa depende de la distancia y de la duración?

_(que la tarifa por kilometro sea más alta en hora pico debido a que la tarifa al depender del tiempo los trayectos tenderian a extender su duración aunque se mantenga la distancia)_

**Respuesta 3:** la duración del viaje no existe al pedir el taxi, pero la hora sí. ¿Qué parte de lo que la duración le diría al modelo puede traer `es_hora_pico`?

_(hora pico le va a dar un estimado de que un viaje iniciado en esos periodos puede llegar a durar más que otro que no pertenece a la lista)_

**Lo que confirmó la salida, TODO por TODO:**

A partir de la fecha y hora de inicio, extrajimos la hora y el día de la semana y marcamos los viajes de fin de semana y los de hora pico. En los datos analizados, la mediana de la tarifa por kilómetro fue mayor en hora pico, con 3,52 USD por km frente a 3,22 USD por km fuera de ese horario.

En el paso 5, al representar la hora como un número, la diferencia entre las 23:00 y las 00:00 era de 23 unidades, mientras que entre las 11:00 y las 12:00 era de una. Al codificar la hora con seno y coseno, ambos pares quedaron a la misma distancia, aproximadamente 0,26. Así, el cambio de día se representa como el paso entre dos horas consecutivas.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(No se realizo en clase)_

**Tu razonamiento:**

_(No se realizo en clase)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(No se realizo en clase)_

## Ejercicio 2: zona, codificación y disponibilidad

Solo o en pareja. Notebook: [`starter/ejercicio2_features_zona.ipynb`](./starter/ejercicio2_features_zona.ipynb), sobre el mismo `viajes_taxi.csv`. Completa los 4 `TODO`. La última celda imprime una comprobación por TODO: complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿cuántos viajes tienen `es_tarifa_fija` en 1, y qué tarifa mínima y máxima tienen? ¿Qué te dice eso sobre lo que un modelo lineal puede aprender con esta columna?

Cantidad de viajes con tarifa fija: 300
Tarifa mínima de viajes con tarifa fija: 70.0
Tarifa máxima de viajes con tarifa fija: 70.0
Muestra que un modelo lineal capturara una relación fuerte en estos viajes con respecto a la zona de inicio y llegada. En lugar de depender de otras variables como distancia y hora.

**Respuesta 2:** ¿cuántas columnas crea one-hot para la zona de origen, y cuántas la codificación ordinal? Si el modelo es una regresión lineal, ¿cuál de las dos usarías, y por qué la otra le da información falsa?

_La codificación one-hot crea ocho columnas, una por cada zona de origen. La ordinal usa una sola columna y asigna a cada zona un código del 0 al 7. Para una regresión lineal, elegiría one-hot porque permite estimar un efecto distinto para cada zona sobre la tarifa. Si usamos los códigos ordinales como números, el modelo estima el mismo cambio en la tarifa al pasar del código 0 al 1 que al pasar del 6 al 7, aunque esos números solo sirvan para identificar las zonas._

**Respuesta 3:** ¿qué columnas del dataset no existen al pedir el taxi? ¿Qué pasaría con el modelo si las usaras para entrenar?

_Cuando se solicita el taxi, aún falta conocer cuánto durará el viaje, cuál será la tarifa final y cuánto dejará el pasajero de propina. Usar cualquiera de esos datos como entrada sería una fuga de información (*data leakage*). Si el modelo tiene acceso a ellos durante la evaluación, puede parecer más preciso de lo que sería al cotizar un viaje real._

## Ejercicio 3: dos features para tu proyecto

Usa el mismo archivo de tu exploración de la Semana 8 y copia la plantilla [`plantilla-features/features_proyecto.ipynb`](./plantilla-features/features_proyecto.ipynb) a la carpeta de tu proyecto. Todo lo que pide este ejercicio queda en el notebook: el código de cada feature, la evidencia y la justificación en las celdas de texto.

### Paso 1: el momento de la predicción (5 minutos)

En la primera celda de texto, escribe qué predice tu modelo y en qué momento: qué información existe en ese instante y cuál todavía no.

### Paso 2: construye las 2 features (15 minutos)

Crea 2 columnas nuevas, derivadas de las existentes, cada una en su celda y con su evidencia (una correlación, una diferencia de promedios). Al menos una tiene que salir de uno de tus hallazgos de la exploración. Si pruebas una idea que no aporta, deja la celda y escribe por qué la descartas: también es evidencia.

### Paso 3: justifica cada feature (5 minutos)

Debajo de cada feature: de qué hallazgo o conocimiento del dominio sale, qué evidencia muestra que aporta, y por qué existe en el momento de predecir. Si alguna es categórica, di qué codificación usarías según el modelo que planeas entrenar. Antes de hacer commit, reinicia el kernel y corre todo.

**Ruta de tu notebook de features en tu fork:**

laboratorios/semana-09-sesion-01/plantilla-features/features_proyecto.ipynb

## Antes de la próxima sesión

**Lectura:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

Para escalar la distancia antes de entrenar, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

Calcularía la media y la desviación estándar de la distancia solo con los viajes de entrenamiento. Luego usaría esos mismos dos valores para escalar los viajes de entrenamiento, los de prueba y cualquier viaje nuevo. Es lo que hace el artículo al ajustar StandardScaler con X_train y aplicarlo a ambos conjuntos. Sí cambia. Si en el conjunto de prueba hay más viajes largos, incluirlos podría subir la media y cambiar cómo se escalan incluso los viajes de entrenamiento lo que es fuga de información: los datos reservados para evaluar el modelo ya influyeron en su preparación. La métrica puede quedar igual, según el modelo, pero la prueba pierde su independencia.
