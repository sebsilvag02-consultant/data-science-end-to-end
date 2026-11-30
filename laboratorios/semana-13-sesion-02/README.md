# Semana 13, Sesión 2: Monitoreo en producción I: métricas de rendimiento

> Objetivo de la sesión: definir las métricas de monitoreo del modelo de tu proyecto en producción, distinguiendo métricas de sistema (latencia, disponibilidad) de métricas de modelo (desempeño).

**Lectura previa de esta sesión:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 8: Data Distribution Shifts and Monitoring.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los laboratorios de hoy son scripts. El Ejercicio 1 no necesita levantar uvicorn: `simular_noviembre.py` le manda las peticiones al servicio con `TestClient`, como las pruebas.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿por qué no alcanza con vigilar la salud y el volumen de peticiones del servicio? ¿Qué hay que medir además?**

La salud y el volumen confirman que el servicio recibe y atiende peticiones. Además mediría latencia y errores del servicio, calidad de las predicciones frente a resultados reales y cambios en las entradas o salidas. La métrica de calidad debe reflejar el problema, como MAE para tarifas o recall para fraude.

**El artículo dice que la verdad (ground truth) a veces llega con demora, o no llega. ¿Qué propone medir mientras tanto?**

Datadog propone vigilar cambios en las distribuciones de entradas y predicciones. Son señales tempranas que pueden medirse sin etiquetas, como la fracción de pagos enviados a revisión. Para confirmar un cambio de calidad hace falta comparar con los resultados reales.

## Pregunta de apertura

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

La API puede mantener su disponibilidad y latencia mientras el error de tarifa aumenta. Uniría cada predicción con el cobro real por `id_prediccion` y compararía el MAE semanal por versión con el MAE de referencia.

## Ejercicio 1: la tarifa, instrumentada

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa con la versión 1 del modelo (la red de 64 neuronas), ahora con dos agregados. Un middleware (una función que corre alrededor de cada petición) mide cuánto tarda cada predicción y con qué código responde; `/metricas` resume esas mediciones. Y cada predicción queda guardada en `predicciones.jsonl`, con un identificador que la app guarda junto al viaje. [`simular_noviembre.py`](./starter/ejercicio1/simular_noviembre.py) manda al servicio los 1156 viajes de noviembre y escribe `cobros.csv`, lo que el sistema de cobros anotó al terminar cada viaje: el identificador de la predicción y la tarifa cobrada (no lo modifiques). [`desempeno.py`](./starter/ejercicio1/desempeno.py) une las dos cosas y calcula el error por semana. Los 4 `TODO`: medir la latencia, resumir las métricas, guardar cada predicción y calcular el error por semana.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python simular_noviembre.py
python desempeno.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** los 1156 viajes recibieron su tarifa. ¿Qué dicen `/metricas` y `desempeno.py`? ¿Qué podrías afirmar sobre el servicio en noviembre?

En el punto de partida, las tarifas se devuelven aunque las métricas aún no se recojan y `desempeno.py` no pueda informar el MAE semanal. Solo se puede afirmar que el servicio respondió a esos viajes. En Desarrollo, `/metricas` aún tiene un error de nombre, `latencias_ma` en lugar de `latencias_ms`, y el reporte semanal sigue pendiente.

**Respuesta 2 (TODO 1 y 2):** antes de correr la simulación, ¿qué latencia p95 esperas, y cuántos errores de validación? ¿Esperas que la latencia cambie entre la primera y la última semana del mes?

Esperaría un p95 de unos pocos milisegundos en la simulación local y **tres errores de validación** por las peticiones incompletas que introduce el script. No esperaría un cambio sistemático de latencia entre semanas con el mismo modelo y una carga similar.

**Respuesta 3 (TODO 3):** el servicio devuelve `id_prediccion` y lo guarda en el registro. ¿Para qué lo necesita el sistema de cobros? ¿Qué pasaría si solo se guardaran la fecha y la tarifa estimada?

El sistema de cobros guarda `id_prediccion` para asociar cada tarifa cobrada con su predicción y la versión que la generó. La fecha y la tarifa estimada se pueden repetir entre viajes. Usarlas como claves podría producir cruces ambiguos y un MAE incorrecto.

**Respuesta 4 (TODO 4):** el MAE en prueba de la versión 1 fue 1.17. Antes de correr `desempeno.py`, ¿qué esperas para cada semana de noviembre?

Esperaba cifras cercanas a **1,17 USD** si las condiciones de noviembre se mantenían. Al contrastar el CSV que reúne predicción y cobro, el MAE fue **1,1792**, **1,3403**, **4,2916** y **4,3042 USD** en las semanas del 2, 9, 16 y 23, respectivamente. Ese cálculo usa el CSV de la Semana 14, pues el registro de Desarrollo de esta sesión omite la tarifa estimada y el reporte no implementa todavía la unión.

**Lo que mostró el monitoreo:**

_(anota la latencia p95, los errores de validación y de servidor, y el MAE de cada semana)_

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO

**Tu razonamiento:**

NO SE REALIZO

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO

## Ejercicio 2: el fraude, cuando la verdad tarda tres semanas

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de fraude guardó los 5874 pagos que evaluó en noviembre en [`predicciones_fraude.csv`](./starter/ejercicio2/predicciones_fraude.csv): la probabilidad, si mandó el pago a revisión y cuánto tardó. Un fraude se confirma cuando el titular de la tarjeta reclama el cobro, entre 2 y 21 días después; los confirmados están en [`contracargos.csv`](./starter/ejercicio2/contracargos.csv). Hoy es 14 de diciembre. [`monitoreo_fraude.py`](./starter/ejercicio2/monitoreo_fraude.py) arma el reporte del mes. Los pasos 1 a 3 tienen `TODO`: la latencia p95 por día, la tasa de alertas por semana y los fraudes confirmados hasta hoy. Los pasos 4 (el recall de las semanas cuyos fraudes ya se confirmaron) y 5 (las alertas) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python monitoreo_fraude.py`.

**Respuesta 1:** el reporte da tres tipos de alerta. ¿Cuáles son de sistema y cuáles de modelo? ¿El día de la latencia alta coincide con alguna semana de recall bajo?

El **p95 diario** es una métrica de sistema. La **tasa semanal de alertas** es una señal indirecta del modelo y el **recall** con etiquetas maduras mide su desempeño. Con los umbrales del ejercicio, el pico de **78,2 ms** del **10 de noviembre** cae en la semana del 9, con recall **0,7361**. 

**Respuesta 2:** la tasa de alertas se puede calcular el mismo día; el recall, tres semanas después. ¿Qué semana mostró primero el problema la tasa de alertas, y cuándo lo confirmó el recall? ¿Por qué la tasa de alertas no alcanza para decir que el modelo empeoró?

La semana del **16 de noviembre** fue la primera en quedar bajo el umbral de la tasa de alertas, con **5,03 %** de pagos enviados a revisión. El **13 de diciembre** maduró esa semana y el recall confirmó la caída a **0,2763**, con **21 de 76 fraudes** detectados. La tasa de alertas solo mide cuántos pagos se marcan. Podría caer si hay menos fraudes reales o si cambia la mezcla de pagos.

**Respuesta 3:** ¿por qué el reporte no muestra el recall de la semana del 23 de noviembre, si ya hay fraudes confirmados de esa semana?

Al corte del **14 de diciembre**, todavía podían confirmarse fraudes de esa semana. El domingo **29 de noviembre** más **21 días** da el **20 de diciembre**. Medir antes dejaría fuera contracargos tardíos y podría sesgar el recall.

**Si terminas antes:** cambia `HOY` a `"2026-11-30"` y vuelve a correr. ¿Qué semanas tienen recall? ¿Desde qué día el reporte puede mostrar la caída del recall de la semana del 16?

Al recalcular al **30 de noviembre**, solo se muestra la semana del **2 de noviembre**, con recall **0,7671**. La caída de la semana del **16** se puede informar desde el **13 de diciembre**, 21 días después del domingo 22.

## Ejercicio 3: el monitoreo de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio de las dos sesiones anteriores. Esta vez no hay plantilla.

### Entregable 1: el servicio, instrumentado

- Un middleware que mida la latencia y el código de cada predicción, y una ruta `/metricas` con, al menos, la cantidad de peticiones, los errores de validación, los errores de servidor y la latencia p50 y p95.
- Cada predicción queda en un registro (un archivo JSONL en `monitoreo/`, por ejemplo) con su identificador, el momento, la versión del modelo, la entrada y la salida. Lo que haga falta para unirla después con la verdad tiene que estar en ese registro.
- Pruebas en `servicio/test_api.py` que comprueben que una predicción queda registrada y que `/metricas` separa los errores de validación de los de servidor, con un registro temporal (`tmp_path`).

### Entregable 2: `monitoreo/desempeno.py`

Une el registro con la verdad de tu proyecto y calcula la métrica de la Semana 11 por período (día o semana) y por versión. Si en tu proyecto la verdad no llega, o llega muy tarde, define una métrica que se pueda calcular antes y explica qué te dice y qué no.

### Entregable 3: `docs/monitoreo.md`

Una tabla con cada métrica que vigilas: si es de sistema o de modelo, de dónde sale, cuándo se conoce y con qué umbral alerta.

**¿Cuánto tarda en llegar la verdad en tu proyecto, y qué métrica te avisa mientras tanto?**

En Transfermarkt la etiqueta se conoce aproximadamente un año después de la valoración. El reporte espera **430 días desde el cierre de cada semana**. Mientras tanto sigo la tasa de predicciones positivas por semana y versión. En la semana inmadura de la simulación fue **42,5 %** frente a **33,48 %** de referencia. La alerta se activa si la diferencia absoluta supera **10 puntos porcentuales** con al menos 100 predicciones. 

**¿Qué falla de tu modelo no vería ninguna de tus métricas de sistema?**

Un cambio en el mercado podría aumentar los falsos negativos aunque la API siga devolviendo 200 con baja latencia. Se detectaría al unir por jugador y fecha las predicciones con las etiquetas maduras y comparar la balanced accuracy por versión. En la semana madura simulada fue **0,7077**. 

## Antes de la próxima sesión

**Lectura:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe el servicio son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?
