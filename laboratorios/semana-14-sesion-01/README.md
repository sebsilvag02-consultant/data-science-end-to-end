# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

Hay **deriva de datos** cuando cambia la distribución de las entradas, como una semana con más viajes al aeropuerto. Hay **deriva conceptual** cuando cambia la relación entre las entradas y lo que se quiere predecir, como un aumento de la tarifa por taxímetro para los mismos trayectos.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

El desempeño indica si el modelo se está equivocando más cuando hay resultados reales. Vigilar las entradas puede avisar antes de que lleguen esos resultados y ayuda a identificar qué cambió. Si las entradas se mantienen estables y empeora el desempeño, conviene investigar si cambió su relación con la variable objetivo.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió la relación entre las características del viaje y la tarifa cobrada. Un aumento de tarifa produciría ese patrón. Si las zonas, distancias y horas se mantienen, mirar solo esas entradas puede pasar por alto el cambio. Lo comprobaría comparando la estimación con el cobro real y revisando si cambió la regla tarifaria.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Esperaba un PSI bajo y distinto de cero por el azar de muestrear 300 viajes. En 200 semanas normales, los máximos fueron **0,1214** para distancia y **0,1091** para zona. El MAE máximo fue **1,3164 USD**.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

Para el feriado esperaba PSI más alto y un MAE que podía subir o bajar según la mezcla de viajes. En la ventana con peso 4, el PSI fue **0,1887** para distancia y **0,1964** para zona, con MAE de **0,9694 USD**. Con el aumento esperado del 20 %, los viajes se mantienen y el MAE sube. En esa ventana, los PSI fueron **0,0767** y **0,0615**, y el MAE **4,1638 USD**.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

El MAE medio bajó de **1,1919 a 0,9440 USD** al pasar de peso 1 a peso 8, aunque el PSI de distancia subió de **0,0510 a 0,5422**. Esa mezcla incluyó más viajes de un segmento en el que el modelo tuvo menos error. El PSI mide el cambio de mezcla y el MAE mide la calidad en esa mezcla.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

Elegiría **0,15**. Con ese umbral hubo **0 falsas alarmas en 200 semanas normales** y se detectaron **195 de 200 semanas de feriado con peso 4 (97,5 %)**.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | _(…)_ | _(…)_ | _(…)_ |
| Feriado, aeropuerto ×4 | _(…)_ | _(…)_ | _(…)_ |
| Aumento de 20% | _(…)_ | _(…)_ | _(…)_ |

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO

**Tu razonamiento:**

NO SE REALIZO

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

En la semana normal, los PSI de distancia y zona fueron **0,0534** y **0,0546**, sin alerta. En el feriado fueron **0,2580** y **0,2211**, con alerta. En la semana del aumento fueron **0,0578** y **0,0477**, sin alerta. Ese último resultado es coherente con un cambio en el cobro que conserva las entradas.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La alerta de **MAE semanal por versión** habría detectado el deterioro. En la simulación de diez ventanas por intensidad, el MAE medio subió de **1,1919 a 4,0505 USD** con el aumento del 20 %. Hay que esperar a que se registren los cobros y se puedan unir con las estimaciones.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

Con **PSI alto y MAE estable**, revisaría calidad de datos y segmentos porque cambió la mezcla. Con **PSI estable y MAE alto**, investigaría cambios tarifarios, fallas del modelo y variables que el PSI no cubre. Con **ambos elevados**, mediría el error por segmento para saber cuánto explica el cambio de mezcla. Si ambos están estables, mantendría el monitoreo habitual.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Podría aumentar la proporción de viajes nocturnos y mantenerse la distribución de distancia y zona de origen. El monitor actual podría pasar por alto ese cambio porque no mide la hora. El MAE subiría si el modelo se equivoca más de noche. Lo comprobaría con los cobros y el error por franja.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

En Transfermarkt es plausible que una campaña de fichajes cambie la mezcla de edades y posiciones. Al dar más peso a defensores de 30 años o más, la balanced accuracy media bajó de **0,7017 a 0,6920**. Una caída hipotética de la demanda de jugadores sub-25 cambió el riesgo para los mismos perfiles. En esa simulación la métrica cayó a **0,4664**, con el mismo PSI que en las ventanas normales.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

Verificaría la fuente de datos y qué segmento disparó la alerta. Seguiría la cobertura y el desempeño del segmento cuando maduren sus etiquetas, antes de decidir si reentrenar. En la simulación de Transfermarkt, el umbral **0,10** en ventanas de **215 valoraciones** detectó el **100 %** de la deriva de datos simulada y alertó en el **2 %** de las ventanas normales.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.