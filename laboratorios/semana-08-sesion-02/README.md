<<<<<<< Updated upstream
# Semana 8, Sesión 2: Exploración y visualización de datos

> Objetivo de la sesión: explorar el dataset de tu proyecto con estadística descriptiva y visualizaciones para identificar patrones, outliers y supuestos que romperían un modelo antes de entrenarlo.

**Lectura previa de esta sesión:** ["A Data Scientist's Essential Guide to Exploratory Data Analysis"](https://towardsdatascience.com/a-data-scientists-essential-guide-to-exploratory-data-analysis-25637eee0cf6/), Towards Data Science.

**Referencia de esta sesión:** [Machine Learning Zoomcamp, Módulo 1 (DataTalksClub)](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Requisitos antes de esta sesión

pandas y matplotlib ya vienen en el Codespace. En tu laptop, instálalos con `pip install -r requirements.txt` desde la raíz del repositorio. Verifica con:

```
python3 -c "import matplotlib; print(matplotlib.__version__)"
```

Los laboratorios de hoy son notebooks de Jupyter, como el diagnóstico de la Semana 4: cada gráfico aparece debajo de la celda que lo dibuja. Una exploración se lee para decidir qué hacer con los datos; por eso va en un notebook y no en un script.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué preguntas responde la exploración de datos antes de entrenar cualquier modelo?**

_En el análisis exploratorio revisamos cuántas observaciones y variables hay, de qué tipo es cada variable y cómo se distribuyen sus valores. Buscamos datos faltantes, registros duplicados, valores atípicos y categorías poco representadas. También examinamos las relaciones entre variables y, cuando corresponde, calculamos sus correlaciones. Con lo que encontramos, decidimos qué datos requieren limpieza, qué variables conviene transformar y cuáles vale la pena probar en el modelo._

**El artículo distingue la exploración de una sola variable de la exploración de la relación entre dos. ¿Qué herramienta propone para cada una?**

_El artículo propone empezar por revisar cada variable por separado. Sugiere calcular estadísticas descriptivas y usar histogramas para las variables numéricas y gráficos de barras para las categóricas. Al comparar dos variables numéricas, recomienda usar diagramas de dispersión para ver cómo se relacionan y coeficientes de correlación para medir esa asociación. Si hay varias variables, una matriz de correlación o un mapa de calor permite revisar las relaciones de un vistazo. El artículo también presenta ydata-profiling como una herramienta para automatizar estos análisis.._

## Pregunta de apertura

Entrenas un modelo que predice la tarifa de un viaje en taxi. Sin que lo sepas, 15 de los 3000 viajes tienen una tarifa de 999.99 por un error de captura. ¿Qué le pasa al modelo? ¿Lo notarías mirando solo su resultado final?

_Si dejamos esas 15 observaciones en los datos de entrenamiento, el modelo las usará para ajustarse. Son apenas el 0,5 % del total, pero sus tarifas se alejan tanto de las habituales que podrían influir bastante en el ajuste. En una regresión que minimiza el error cuadrático, los errores grandes pesan más y el modelo podría terminar sobreestimando la tarifa de algunos viajes. El efecto depende del algoritmo y de cómo se distribuyen las demás tarifas. Esos registros pueden pasar desapercibidos si solo miramos las predicciones finales o una métrica global. Antes de entrenar, revisaría cómo se distribuyen las tarifas, prestaría atención a los importes más altos y comprobaría si los valores atípicos corresponden a viajes válidos o a errores de registro._

## Ejercicio 1: resumen, distribución y atípicos

Notebook: [`starter/ejercicio1_explorar.ipynb`](./starter/ejercicio1_explorar.ipynb), sobre [`starter/viajes_taxi.csv`](./starter/viajes_taxi.csv): 3000 viajes en taxi de Nueva York, con fecha y hora de inicio, zona de origen y de destino, distancia, duración, pasajeros, método de pago, tarifa y propina. Ya lee el archivo y arma los gráficos; faltan 4 `TODO`. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1), antes de ver la solución:** en `describe()`, ¿qué dos valores de la tabla te harían sospechar de un error sin necesidad de graficar nada?

_Empezaría por revisar la tarifa más baja y la más alta. Un cobro de 999,99 dólares sería inusual para un viaje de taxi común, y si encontrara una tarifa negativa, revisaría de dónde salió. También compararía la media con la mediana. Si hay una diferencia marcada entre ambas, comprobaría cuánto cambia el promedio al dejar fuera los valores extremos._

**Respuesta 2 (TODO 2):** mira el histograma después del TODO 2. ¿Por qué casi todo el histograma queda comprimido a la izquierda?

_Tomaría la regla del IQR como un primer filtro. Para saber si una tarifa inusual tiene sentido, miraría cuánto duró el viaje, qué distancia recorrió y en qué zonas empezó y terminó. Un cobro alto puede ser razonable en un trayecto largo. Si el viaje duró apenas unos minutos y costó 999,99 dólares, revisaría el registro con más cuidado. Antes de decidir qué hacer con esas tarifas, comprobaría si aparecen en otros viajes de características similares o si son casos aislados._

**Respuesta 3 (TODO 3 y 4):** la regla del IQR marca más de 300 viajes con tarifa atípica. ¿Esperas que todos sean errores? ¿Cómo lo averiguarías?

_Tomaría la regla del IQR como un primer filtro. Para saber si una tarifa inusual tiene sentido, miraría cuánto duró el viaje, qué distancia recorrió y en qué zonas empezó y terminó. Un cobro alto puede ser razonable en un trayecto largo. Si el viaje duró apenas unos minutos y costó 999,99 dólares, revisaría el registro con más cuidado. Antes de decidir qué hacer con esas tarifas, comprobaría si aparecen en otros viajes de características similares o si son casos aislados_

**Lo que confirmó la salida, TODO por TODO:**

_La regla del rango intercuartílico (IQR) fijó un límite inferior de −13,85 USD y un límite superior de 60,40 USD. En total, se marcaron 334 viajes como atípicos (11,13 %). Los 334 superaron el límite superior y ninguno quedó por debajo del inferior. Entre los casos señalados hubo tarifas de 70 USD y de 999,99 USD. Ambos importes exceden el umbral, aunque su validez depende de las características del viaje._

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_No se realizo durante la clase_

**Tu razonamiento:**

_No se realizo durante la clase_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_No se realizo durante la clase_

## Ejercicio 2: relaciones entre variables

Solo o en pareja. Notebook: [`starter/ejercicio2_relaciones.ipynb`](./starter/ejercicio2_relaciones.ipynb), sobre el mismo `viajes_taxi.csv`. Quita solo los errores que el Ejercicio 1 ya confirmó y completa los 5 `TODO`: dispersión de distancia contra tarifa, propina por método de pago, correlaciones con la tarifa, y pasajeros vacíos o en 0. La última celda imprime una comprobación por TODO: completa los 5 hasta que todas digan `OK`.

**Hallazgo 1: qué muestra el gráfico de distancia contra tarifa, además de la tendencia general.**

_La distancia y la tarifa muestran una relación lineal positiva fuerte, con una correlación de Pearson de 0,9602. En el gráfico llama la atención un grupo de 300 viajes que costaron exactamente 70 USD, con distancias que van de 0 a 45,43 km. Este patrón podría deberse a una tarifa fija, a un tope en el cobro o a la forma en que se registraron los viajes. Revisaríamos por separado los casos en los que se cobró una tarifa pese a que la distancia registrada fue de 0 km._

**Hallazgo 2: qué pasa con la propina según el método de pago, y si crees que describe a los pasajeros o al sistema que registra los datos.**

_En los 888 viajes pagados en efectivo, la propina registrada fue siempre de cero. En los 2.027 viajes pagados con tarjeta, todos registraron una propina y el promedio fue de 4,73 USD. La diferencia podría deberse a la forma en que el sistema registra los pagos. Si solo guarda las propinas pagadas con tarjeta, un pasajero que dejó propina en efectivo podría figurar con un cero._

**Hallazgo 3: la duración tiene una correlación con la tarifa tan alta como la distancia. Si el modelo tiene que estimar la tarifa en el momento en que alguien pide el taxi, ¿puede usar la duración?**

_La duración y la distancia tienen correlaciones similares con la tarifa, de 0,9559 y 0,9602, respectivamente. Si queremos predecir la tarifa al solicitar el taxi, usar la duración real produciría una fuga de información (*data leakage*), porque ese dato solo se conoce al terminar el viaje. Podríamos usar una duración estimada a partir de la ruta y del tráfico, siempre que esté disponible en el momento de la solicitud.._

## Ejercicio 3: explora el dataset de tu proyecto

Usa el archivo que tu pipeline de la Semana 7 deja listo para modelar. Copia la plantilla [`plantilla-eda/explorar_proyecto.ipynb`](./plantilla-eda/explorar_proyecto.ipynb) a la carpeta de tu proyecto: el notebook es tu entregable, con el código, lo que mostró y lo que concluyes en el mismo lugar.

### Paso 1: resumen y variable objetivo (5 minutos)

Reemplaza la ruta del archivo y el nombre de la columna que tu modelo va a predecir. Corre los pasos 1 a 3: filas, columnas, faltantes por columna, la distribución del objetivo y cuántos atípicos marca el IQR.

### Paso 2: relaciones (10 minutos)

Completa el paso 4: la relación entre tu objetivo y la variable que esperas que más influya.

### Paso 3: tres hallazgos que afectarían el modelado (10 minutos)

En el paso 5 del notebook, para cada hallazgo: una celda de código con el número o el gráfico que lo confirma, y debajo, en la celda de texto, qué encontraste y qué cambia en el modelo por su causa (una fila que quitas, una columna que no puedes usar, una variable que hay que transformar). Antes de hacer commit, reinicia el kernel y corre todo.

**Ruta de tu notebook de exploración en tu fork:**

_laboratorios/semana-08-sesion-02/plantilla-eda/explorar_proyecto.py_

## Antes de la próxima sesión

**Lectura:** ["Feature Engineering that Makes Business Sense"](https://towardsdatascience.com/feature-engineering-that-makes-business-sense-419b9403236e/), Towards Data Science.

La tarifa fija de JFK y la hora del día no existen como columnas del dataset de taxis. ¿Cómo le darías esa información a un modelo?

_Podríamos usar las zonas de origen y destino para crear es_tarifa_fija, una variable que toma el valor de 1 si el trayecto coincide con una ruta de JFK donde podría aplicarse una tarifa fija, y 0 en los demás casos._