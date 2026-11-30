# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Antes de presentar, averiguaría qué decisión debe tomar la audiencia, qué le interesa y cuánto conoce del tema. Para gerencia usaría lenguaje llano, comparaciones y unidades del negocio. Para el equipo de datos conservaría los términos técnicos que necesita para revisar el método.


**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

El artículo recomienda exponer los supuestos, las limitaciones y el grado de confianza al presentar los resultados. Para gerencia explicaría cómo afectan la decisión. El detalle de las fuentes y del método puede ir en un apéndice para el equipo técnico.


## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

_(la primera oración para un científico de datos)_

_(la primera oración para quien paga)_

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

Diría que en la semana del 16 de noviembre **47,1 % de los viajes costaron más de un 20 % por encima de lo estimado**, frente al **2,7 %** de la primera semana. Eso muestra en cuántos viajes la diferencia pudo sorprender al pasajero.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

- **Métrica:** el gráfico técnico usa el MAE en USD y una línea de referencia de **1,17 USD**. El ejecutivo muestra el porcentaje de viajes cuyo cobro superó la estimación en más del 20 %.
- **Título:** el técnico identifica el error semanal por tipo de tarifa. El ejecutivo destaca que el problema aumentó al final de noviembre.
- **Series y colores:** el técnico usa dos barras por semana, azul para taxímetro y naranja para tarifa fija. El ejecutivo usa una barra por semana, en gris las dos primeras y en naranja oscuro las dos últimas, con el porcentaje escrito encima.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

_(título)_

_(hasta cuatro líneas: qué se midió, cómo, qué se concluye, qué limitación tiene)_

**Diapositiva ejecutiva** (para la gerente de operaciones):

_(título)_

_(hasta cuatro líneas: qué pasó, qué cuesta, qué recomiendan, qué necesitan de ella)_

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO

**Tu razonamiento:**

NO SE REALIZO

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

«La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359 dolares, 2.7 veces una semana normal.» Para decidir, la gerente necesita una acción concreta, saber quién la ejecutaría y con qué recursos, y conocer el costo estimado de esperar. Si ese patrón durara cuatro semanas, el sobrecosto sería de **5.968 USD** con los supuestos del ejercicio.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.



**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

Mencionaría en el mensaje ejecutivo que el costo es una estimación y dejaría en el técnico el supuesto de **40 USD por fraude omitido**, los **3 USD por falsa alarma** y el cálculo de sensibilidad. Si un fraude omitido costara **20 USD**, el exceso de cuatro semanas bajaría de **5.968 a 2.990 USD**. Mantendría la revisión del deterioro y volvería a comparar el costo y la capacidad de revisión antes de cambiar el umbral.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

Usé **unos 97.000 EUR menos de costo estimado de errores por cada 1.000 valoraciones** frente a la alternativa evaluada. Sale de restar **959.726 EUR** a **1.056.752 EUR**, los costos medios de la validación temporal. El cálculo supone **10.000 EUR por depreciación omitida** y **2.000 EUR por revisión innecesaria**. 

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

En ambas versiones expliqué que la calidad se confirma con retraso. En la técnica se indica que el reporte espera **430 días** después del cierre semanal y se muestra que, con deriva conceptual simulada, cayó la balanced accuracy mientras el PSI se mantuvo estable. En la ejecutiva se explica que las caídas se confirman **aproximadamente un año después** y que el puntaje sirve para priorizar revisiones.

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?