# Semana 12, Sesión 2: Despliegue de modelos como servicio de predicción

> Objetivo de la sesión: exponer el modelo entrenado de tu proyecto como un servicio de predicción mediante una API, empaquetado en un contenedor, con pruebas de su contrato de entrada y salida.

**Lectura previa de esta sesión:** ["Journey to Full-Stack Data Scientist: Model Deployment"](https://towardsdatascience.com/journey-to-full-stack-data-scientist-model-deployment-f385f244ec67/), Towards Data Science.

**Referencia de esta sesión:** [Machine Learning Zoomcamp, Módulo 5 (DataTalksClub)](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Requisitos antes de esta sesión

Nada nuevo que instalar: FastAPI y uvicorn ya llegaron con el contenedor reconstruido la sesión pasada. Los laboratorios de hoy son scripts y un `Dockerfile`. El servicio escucha en el puerto 8000: cuando lo levantes, aparece en la pestaña **Ports** como "Servicio de predicción (Semana 12)", y su documentación interactiva queda en la ruta `/docs` de ese puerto.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué pasos separan un modelo entrenado en un notebook de un modelo que otra aplicación puede usar?**

Alex Davis guarda el modelo entrenado con joblib, define el formato de entrada y un endpoint de predicción con FastAPI, prueba la respuesta JSON y empaqueta el servicio con sus dependencias en Docker. Otra aplicación ya puede hacer una petición HTTP al endpoint. 
**¿Para qué usa el artículo un contenedor, si el servicio ya corre en la máquina de quien lo escribió?**

El contenedor fija el entorno de ejecución y empaqueta el código, el artefacto y sus dependencias. Así, quien recibe la imagen puede ejecutar el mismo servicio en otra máquina con Docker. 

## Pregunta de apertura

La sesión pasada, la app leía las tarifas de una tabla calculada de noche. Cuando un pasajero escribe un destino que no estaba reservado, no hay ninguna fila que leer. ¿Qué tendría que existir para que la app le pregunte al modelo en ese momento, y qué le mandaría?

La app necesita un servicio que cargue el pipeline entrenado y conteste en `POST /predecir`. Enviaría fecha y hora, zonas de origen y destino, distancia estimada y, si los conoce, pasajeros y método de pago. 

## Ejercicio 1: la tarifa, como servicio

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`servicio.py`](./starter/ejercicio1/servicio.py) es una API de FastAPI con dos rutas: `/salud`, que dice si el servicio está vivo y tiene su modelo, y `/predecir`, que recibe un viaje como JSON y devuelve la tarifa estimada. El viaje llega como lo conoce la app (fecha y hora, zonas, distancia, pasajeros, método de pago), y [`features_taxis.py`](./starter/ejercicio1/features_taxis.py) calcula el resto de las features igual que se calcularon para entrenar. [`test_servicio.py`](./starter/ejercicio1/test_servicio.py) prueba la API sin levantarla, y el [`Dockerfile`](./starter/ejercicio1/Dockerfile) la empaqueta. Los 5 `TODO`: el esquema de entrada, la predicción, dos pruebas y el comando del contenedor.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
pytest -v
uvicorn servicio:app --port 8000
```

Con el servicio levantado, abre el puerto 8000 desde la pestaña **Ports**, agrega `/docs` a la dirección y prueba `/predecir` con **Try it out**. También desde otra terminal:

```
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{"fecha_hora_inicio": "2026-11-05 08:30", "zona_origen": "Midtown", "zona_destino": "JFK Airport", "distancia_km": 26.4, "pasajeros": 2, "metodo_pago": "tarjeta"}'
```

**Respuesta 1 (antes de los TODO):** sin resolver, `/salud` dice que el modelo está cargado, `/predecir` responde 200 y `pytest` dice `3 passed`. ¿Qué de esa salida debería preocuparte?

La salud confirma que pudo cargar el archivo. Un HTTP 200 también puede venir de una respuesta provisional. En el código inicial, las dos pruebas de predicción carecen de aserciones. En Desarrollo, al probar el viaje de Midtown a JFK, la ruta lanzó un `KeyError` al seleccionar columnas derivadas antes de calcularlas.

**Respuesta 2 (TODO 1):** con el esquema completo, ¿qué esperas que responda el servicio a un viaje sin `distancia_km`? ¿Y a uno sin `zona_origen`?

El esquema acepta la omisión de `distancia_km` y la deja en `None`, para que el pipeline pueda imputarla. En la implementación guardada, la ruta todavía falla al seleccionar las variables derivadas. Si falta `zona_origen`, FastAPI devuelve **422** y señala `body.zona_origen` como campo requerido.

**Respuesta 3 (TODO 2):** el modelo se entrenó con `hora_sin`, `hora_cos` y `es_hora_pico`, pero la app manda solo la fecha y hora. ¿Qué pasaría si el servicio calculara `es_hora_pico` con otras horas que las del entrenamiento?

El modelo recibiría un significado distinto para la misma variable. Un viaje de las 8 h de un día laborable podría marcarse fuera de hora pico aunque durante el entrenamiento se marcara como pico. Eso puede alterar la tarifa estimada y dificultar reproducir resultados. Por eso el servicio debe aplicar la regla de `features_taxis.py`.

**Respuesta 4 (TODO 3 y 4):** el código 422 del viaje sin zona de origen, ¿lo produce tu código o FastAPI? ¿La petición llega al modelo?

FastAPI genera el **422** a partir de la validación de Pydantic. La petición se rechaza antes de entrar en el cuerpo de `predecir`, por lo que el modelo no recibe esos datos.

**Respuesta 5 (TODO 5):** construye y corre la imagen con el `CMD` sin resolver (`docker build -t servicio-tarifa .` y `docker run -p 8000:8000 servicio-tarifa`). El log dice que uvicorn está corriendo, pero `curl localhost:8000/salud` falla. ¿Por qué?

El comando inicial de Uvicorn usa `127.0.0.1` dentro del contenedor. El puerto publicado por Docker necesita que el proceso escuche en la interfaz del contenedor. El Dockerfile de Desarrollo ya incluye `--host 0.0.0.0 --port 8000`.

**Lo que respondió el servicio:**

_(anota la tarifa del viaje de Midtown al aeropuerto, y la respuesta completa al viaje sin zona de origen)_

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO

**Tu razonamiento:**

NO SE REALIZO

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO

## Ejercicio 2: el fraude, en el momento del pago

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). La sesión pasada, los pagos se revisaban al día siguiente. Ahora la empresa quiere decidir en el momento del cobro si un pago va a revisión. [`servicio_fraude.py`](./starter/ejercicio2/servicio_fraude.py) expone el mismo gradient boosting en `/evaluar_pago`, que devuelve la probabilidad de fraude y la decisión. Mismo esqueleto del Ejercicio 1: los pasos 1 a 3 tienen `TODO` (el esquema, la probabilidad y la prueba del pago válido); el paso 4 (la decisión con el umbral) y el paso 5 (la prueba del pago sin monto) solo tienen un comentario. El `Dockerfile` ya está completo. Primero `python entrenar_fraude.py`; después resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`.

**Respuesta 1:** levanta el servicio y evalúa dos pagos: uno de madrugada, por app, con tarjeta nueva, dos intentos fallidos y ningún viaje previo; otro de la tarde, con tarjeta conocida y 22 viajes previos. ¿Qué probabilidad y qué decisión recibió cada uno?

El pago por app de las **02:40**, con tarjeta nueva y dos intentos fallidos, obtuvo **0,9996** y `revisar: true`. El pago de las **14:10**, con tarjeta conocida y 22 viajes previos, obtuvo **0,0159** y `revisar: false`. Se usó el umbral **0,10**.

**Respuesta 2:** el servicio devuelve la decisión (`revisar`) además de la probabilidad. ¿Qué gana la app con eso? ¿Qué tendría que cambiar si la empresa decide mañana que el umbral es 0.20?

La app puede usar la decisión del servicio directamente y conservar la probabilidad para mostrarla o registrarla. Si la política pasa a **0,20**, cambiaría el umbral del servicio y lo volvería a desplegar. El modelo puede seguir produciendo las mismas probabilidades.

**Respuesta 3:** el mismo pago, evaluado por este servicio y por el lote de la sesión pasada, ¿da la misma probabilidad? ¿Qué tiene que ser igual en los dos para que así sea?

Sí, si ambos usan el mismo modelo, los mismos datos del pago y la misma preparación. El modelo reentrenado para este servicio produjo la misma huella que la del lote anterior, `377bc8b74cf7`. La API y el lote muestran la probabilidad redondeada a cuatro decimales.

**Si terminas antes:** manda a `/evaluar_pago` un pago con `"monto": "cuarenta"`. ¿Qué responde el servicio, y qué línea de `servicio_fraude.py` produce esa respuesta?

La respuesta es **422**, con un error `float_parsing` en `body.monto`. La declaración `monto: float` en el esquema `Pago` hace que Pydantic rechace «cuarenta» durante la validación de FastAPI.

## Ejercicio 3: el servicio de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el modelo final que registraste en MLflow (Semana 11). Esta vez no hay plantilla. Aunque tu proyecto se despliegue por lotes, el servicio también se construye: es la forma en que otro sistema (tu propio lote, un tablero, otra aplicación) le pide una predicción a tu modelo.

### Entregable 1: el servicio, en `psets/proyecto/servicio/`

- Un script que exporte tu modelo final desde MLflow a `servicio/modelo.joblib` (`mlflow.sklearn.load_model("runs:/<run_id>/modelo")` y `joblib.dump`). El archivo no se sube: se regenera con ese script.
- `servicio/api.py`, con `/salud` y una ruta de predicción. El esquema de entrada recibe los datos como los conoce quien llama, y el servicio calcula las features con las mismas funciones de tu `modelado/pipeline_proyecto.py`, importadas desde ahí (`from modelado.pipeline_proyecto import ...`), no copiadas.
- `servicio/Dockerfile` y `servicio/requirements.txt`, con la misma versión de scikit-learn con que entrenaste. La imagen se construye desde `psets/proyecto/`, porque necesita `modelado/` además de `servicio/`: `docker build -f servicio/Dockerfile -t <tu-servicio> .`

El servicio corre desde `psets/proyecto/`: `uvicorn servicio.api:app --port 8000`. El archivo [`psets/proyecto/conftest.py`](../../psets/proyecto/conftest.py) hace que las pruebas también encuentren `modelado/` desde ahí.

### Entregable 2: `servicio/test_api.py`

Al menos tres pruebas con `TestClient`: `/salud`, una predicción válida con un modelo de prueba (no tu `modelo.joblib`, que no existe en GitHub Actions) y una entrada inválida que recibe 422. El workflow de la sesión pasada ya corre todo lo que hay en `psets/proyecto`: en tu próximo push, GitHub corre también estas pruebas.

### Entregable 3: respuestas

En `proyecto/README.md`, agrega la sección **Cómo correr el servicio**: cómo se exporta el modelo, cómo se construye y se levanta el contenedor, y un ejemplo de petición con su respuesta.

**¿Qué datos recibe tu servicio, y cuáles de tus features calcula él mismo? ¿Cómo sabes que las calcula igual que en el entrenamiento?**

El servicio recibe edad, datos opcionales del jugador como altura, pie y posición, la valoración actual, la previa con su desfase cuando existe y los resúmenes de actividad de 180 y 365 días. Calcula la variación porcentual del valor y dos indicadores de presencia de partidos. El notebook comprobó que las tres variables coinciden con las del CSV de entrenamiento en las **450.078 valoraciones**. El artefacto conserva la preparación ajustada.

**Pega una petición a tu servicio corriendo en el contenedor, y su respuesta:**

Envié `POST /predecir` a Uvicorn dentro del contenedor con este cuerpo:

```json
{
  "edad_anios": 25,
  "valor_actual_eur": 800000,
  "valor_previo_eur": 1000000,
  "desfase_previo_dias": 5,
  "actividad_180d": {"partidos": 0},
  "actividad_365d": {"partidos": 4, "minutos": 240}
}
```

El contenedor devolvió HTTP 200 con este JSON:

```json
{
  "probabilidad_depreciacion": 0.6072585818729519,
  "prediccion": 1,
  "run_id": "98b692c45fa140b29c31617a6b07ee04"
}
```


## Antes de la próxima sesión

**Lectura:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

Tu servicio carga `modelo.joblib`, el archivo que exportaste hoy. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?
