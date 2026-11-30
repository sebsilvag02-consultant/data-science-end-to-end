# Semana 13, Sesión 1: Despliegue en producción: versionado y registro de modelos

> Objetivo de la sesión: versionar y registrar el modelo desplegado de tu proyecto, explicando qué problema resuelve un registro de modelos frente a sobrescribir el mismo archivo cada vez que se reentrena.

**Lectura previa de esta sesión:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 10: Infrastructure and Tooling for MLOps.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El registro de modelos es parte del mismo servidor de MLflow que usas desde la Semana 11: se levanta solo al iniciar el Codespace, en el puerto 5050 (si no responde, `bash .devcontainer/mlflow-server.sh`). Los scripts lo encuentran por la variable `MLFLOW_TRACKING_URI`. Los laboratorios de hoy son scripts.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la gobernanza de modelos, y qué componentes la forman?**

La gobernanza de modelos reúne los controles que se aplican a lo largo de su ciclo de vida. Incluye documentar el desarrollo y los datos, llevar un inventario con versiones, validar con datos históricos, vigilar el modelo desplegado y definir quién aprueba cambios y responde a incidentes. 

**El artículo pide un inventario central de modelos. ¿Qué datos tendría que tener ese inventario sobre cada modelo, y para qué los necesita alguien que no lo entrenó?**

Guardaría el nombre, la versión, el objetivo, el responsable, la metodología y el estado de cada modelo. También vincularía su artefacto, la corrida, los datos de entrenamiento y las métricas de validación. Así, otra persona puede saber qué modelo se usa, a quién consultar y con qué evidencia se aprobó. 

## Pregunta de apertura

La sesión pasada, tu servicio cargaba `modelo.joblib`. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

Registraría la versión exacta y el identificador de cada predicción. Con esa versión y su corrida podría recuperar el artefacto que generó el resultado. Para revertir, movería el alias `produccion` a la versión anterior y reiniciaría el servicio. Si el modelo va dentro de la imagen, volvería a exportarlo y desplegaría esa versión.

## Ejercicio 1: la tarifa, con registro

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa de la sesión pasada, ahora con el modelo en el registro de MLflow en vez de un archivo. [`registrar_modelo.py`](./starter/ejercicio1/registrar_modelo.py) entrena la red neuronal con el número de neuronas que le pases y la registra como una versión nueva del modelo `tarifa-taxis`. [`promover.py`](./starter/ejercicio1/promover.py) pone el alias `produccion` en la versión que le pases. [`versiones.py`](./starter/ejercicio1/versiones.py) lista las versiones con su error y sus alias (no lo modifiques). [`servicio.py`](./starter/ejercicio1/servicio.py) carga la versión que tiene el alias `produccion`. Los 4 `TODO`: registrar, promover, cargar desde el registro y responder qué versión calculó cada tarifa.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python registrar_modelo.py 64
python versiones.py
python promover.py 1
pytest -v
```

**Respuesta 1 (antes de los TODO):** `registrar_modelo.py` dice `Version None`, `versiones.py` no imprime nada y `promover.py` termina con un error. ¿Qué dice el error, y qué te dice sobre lo que hay en el registro?

En un registro vacío, MLflow indica `Registered Model with name=tarifa-taxis not found`. El entrenamiento puede dejar una corrida y su MAE, pero todavía falta crear el modelo registrado y su primera versión para poder asignarle un alias.

**Respuesta 2 (TODO 1):** registra dos versiones, una con 64 neuronas y otra con 8. Antes de correr `versiones.py`, ¿cuántas versiones esperas ver, y qué pasó con la primera cuando registraste la segunda?

Esperaba **dos versiones**. En el registro temporal quedaron la **1**, con 64 neuronas y MAE de **1,1695 USD**, y la **2**, con 8 neuronas y MAE de **1,1877 USD**. La primera conservó su artefacto y su corrida.

**Respuesta 3 (TODO 2 y 3):** pon `produccion` en la versión 2 y levanta el servicio (`uvicorn servicio:app --port 8000`). ¿Qué versión dice `/salud`? Ahora mueve el alias a la versión 1 sin reiniciar uvicorn: ¿qué versión responde el servicio? ¿Y después de reiniciarlo?

Al arrancar con `produccion` en la versión **2**, `/salud` informó **2**. Tras mover el alias a **1**, el proceso siguió sirviendo la **2** porque cargó el pipeline al arrancar. Al recargar el servicio, informó **1**. Para el viaje de Midtown a JFK la tarifa fue **69,98 USD** con la versión 2 y **70,07 USD** con la 1.

**Respuesta 4 (TODO 4):** las pruebas usan un modelo de prueba y una versión inventada, `"7"`, sin servidor de MLflow. ¿Qué prueba falla antes del `TODO 4`, y qué comprueba que el `/salud` no comprobaba?

Falla `test_cada_prediccion_dice_que_version_la_calculo`. Comprueba que `/predecir` devuelva tanto la tarifa de prueba, **20,00 USD**, como `version_modelo: "7"`. La ruta `/salud` solo comprueba qué versión reporta el servicio como cargada.

**Lo que respondió el servicio:**

_(anota la tarifa del viaje de Midtown al aeropuerto con la versión 2 y con la versión 1, y qué dijo `version_modelo` en cada caso)_

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALZO 

**Tu razonamiento:**

NO SE REALZO 

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALZO 

## Ejercicio 2: el ciclo de vida del modelo de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El equipo de fraude entrena modelos candidatos cada tanto, y quiere una regla: una versión llega a `produccion` solo si detecta más fraudes (mayor recall al umbral de 0.10) que la que está ahí. [`ciclo_fraude.py`](./starter/ejercicio2/ciclo_fraude.py) entrena tres candidatos, registra cada uno y decide si lo promueve. Los pasos 1 a 3 tienen `TODO`: registrar una versión con sus métricas, leer la métrica de una versión y averiguar qué versión está en producción. Los pasos 4 (decidir y mover el alias) y 5 (etiquetar la versión con el resultado) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python ciclo_fraude.py`.

**Respuesta 1:** ¿qué versión quedó en producción, y por qué no la última que se registró?

En un registro limpio, el script de Desarrollo promovió la versión **1** y se detuvo al comparar el recall de la versión 2 porque `metrica_de` imprime la métrica y devuelve `None`. Con la devolución numérica corregida en una copia temporal, quedó en producción la versión **2**, gradient boosting, con recall **0,661**. La última, la versión **3**, obtuvo **0,102**.

**Respuesta 2:** la regresión logística muy regularizada tiene la mayor precisión de las tres. ¿Por qué la regla la rechazó? ¿Qué tendría que cambiar en la regla si la empresa decide que las falsas alarmas cuestan más que los fraudes no detectados?

La versión 3 alcanzó la mayor precisión, **0,667**, pero su recall de **0,102** fue inferior al **0,661** de la versión activa. La regla solo compara recall al umbral **0,10**. Si las falsas alarmas fueran más caras, compararía el costo total asignando un peso mayor a los falsos positivos y evaluaría también el umbral.

**Respuesta 3:** abre el modelo `fraude-pagos` en la interfaz de MLflow (puerto 5050, pestaña **Models**). Si dentro de un mes alguien pregunta por qué la versión 3 nunca llegó a producción, ¿dónde está la respuesta?

En el ciclo completado en una copia temporal, la versión **3** quedó con las etiquetas `validacion=rechazada` y `comparada_con=2`. Su `run_id` lleva a la corrida con recall y precisión. El script original se detiene antes de crear la versión 3.

**Si terminas antes:** vuelve a correr `python ciclo_fraude.py`. ¿Cuántas versiones hay ahora, y cuál está en producción? ¿Es lo que esperabas?

En la copia temporal, la segunda ejecución dejó **seis versiones** y mantuvo la **2** en producción. La nueva versión de gradient boosting igualó su recall y la regla exige una mejora estricta. El script de Desarrollo requiere corregir la devolución de la métrica para completar esta comprobación.

## Ejercicio 3: el registro de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio que construiste la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: el modelo, en el registro

- `servicio/registrar_modelo.py`: entrena tu modelo final, guarda su métrica principal en la corrida y lo registra como una versión nueva de un modelo con el nombre de tu proyecto. Cada vez que lo corres crea una versión; ninguna reemplaza a otra.
- `servicio/promover.py`: pone el alias `produccion` en la versión que le pases.
- Al menos dos versiones registradas (por ejemplo, con dos valores de un hiperparámetro), y una de ellas con el alias `produccion`.

Corre los scripts desde `psets/proyecto/` como módulos (`python -m servicio.registrar_modelo`), para que encuentren `modelado/`.

### Entregable 2: el servicio sabe qué versión sirve

- El script que exportaba el modelo (Semana 12) ahora exporta la versión con el alias `produccion`, y guarda su número junto al modelo (por ejemplo, en `servicio/modelo_version.txt`). La imagen lleva los dos archivos adentro: el contenedor no necesita llegar al servidor de MLflow.
- `/salud` y cada predicción responden `version_modelo`.
- Una prueba en `servicio/test_api.py` que compruebe que la predicción incluye la versión, con un modelo de prueba y una versión inventada.

### Entregable 3: `docs/despliegue.md`

Agrega la sección **Versionado y registro**: cómo se llama tu modelo en el registro, qué versión está en producción y con qué métrica, con qué criterio se mueve el alias, y los pasos para volver a la versión anterior.

**¿Con qué criterio decides que una versión nueva de tu modelo pasa a producción? ¿Quién lo decide en tu proyecto, y dónde queda registrada la decisión?**

Para Transfermarkt, la persona responsable del modelo aprueba la promoción si la candidata supera la balanced accuracy de la versión activa con el mismo CSV y corte temporal. Quedó la versión **1** con **0,698477**, frente a **0,696605** de la versión 2. En MLflow quedan la métrica de la corrida, el alias `produccion` y la etiqueta `motivo_ultima_promocion`.

**Si tu servicio corre en un contenedor sin acceso al servidor de MLflow, ¿cómo sabe qué versión está sirviendo?**

La imagen lleva `modelo.joblib` y `modelo_version.txt`. Al cargar el modelo, el servicio verifica que el número coincide con el guardado en el artefacto. En la prueba dentro de un contenedor sin conexión a MLflow, tanto `/salud` como `/predecir` devolvieron `version_modelo: "1"`.

## Antes de la próxima sesión

**Lectura:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?
