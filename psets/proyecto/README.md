# [Nombre de tu proyecto]

> Este es el README de tu proyecto: reemplaza cada sección entre corchetes a medida que avanzas. Escríbelo para alguien que clona tu fork sin haber estado en clase y necesita entender qué hace el proyecto y correrlo, no como una nota para ti.

[Un párrafo: qué problema de negocio resuelve, para quién, y qué predice el modelo. Sale de tu propuesta del PSet 1, que está completa en `docs/`.]

**Métrica de éxito:** [la métrica de negocio y el umbral de decisión del PSet 1]

## Datos

| Fuente | Qué contiene | Cómo se obtiene | Dónde queda |
|---|---|---|---|
| [nombre de la fuente] | [qué filas y columnas trae, desde qué fecha] | [la URL, la API o el procedimiento exacto] | `data/raw/[archivo]` |

Los datos no están en el repositorio. Para regenerarlos desde cero: [los comandos, en orden]. Se completa con el PSet 1.

## Cómo correr el pipeline de datos

[Los comandos, en orden y desde qué carpeta, para ir de la fuente al warehouse: levantar la infraestructura, construir la imagen, subir el flow a Kestra, limpiar, cargar y correr dbt. Cada paso dice qué archivo deja y dónde. Se completa con el PSet 2.]

## Cómo entrenar y evaluar el modelo

[Qué notebook corre cada etapa del modelado, en qué orden, y qué necesita levantado (MLflow). Se completa con el PSet 3.]

## Modelo final

[El modelo elegido, su `run_id` en MLflow y la métrica que lo sostiene. El razonamiento completo está en `docs/decision_modelo.md`. Se completa con el PSet 3.]

## Cómo correr el servicio

Desde la raíz del repositorio instala las dependencias del curso con `pip install -r requirements.txt`. Después ejecuta estos comandos desde `psets/proyecto/`:

```bash
python -m servicio.exportar_modelo
docker build -f servicio/Dockerfile -t transfermarkt-depreciacion .
docker run --rm -p 127.0.0.1:8000:8000 transfermarkt-depreciacion
```

El script resuelve el alias `produccion` de `transfermarkt-depreciacion` en MLflow y exporta el pipeline y su número de versión como `servicio/modelo.joblib` y `servicio/modelo_version.txt`. Si el registro local todavía no tiene el alias, ejecuta el [notebook de versionado](../../laboratorios/semana-13-sesion-01/Desarrollo/ejercicio3.ipynb). Puedes indicar otro registro con `--tracking-uri`. Para correr sin Docker, usa `uvicorn servicio.api:app --port 8000` desde la misma carpeta.

`GET /salud` indica si el modelo está cargado y devuelve `version_modelo` y `run_id`. Para predecir envía los datos del jugador, la valoración actual, la histórica ya localizada (si existe, junto con su desfase) y los resúmenes de actividad de 180 y 365 días. La API calcula la variación porcentual y los indicadores de partidos usando `modelado/pipeline_proyecto.py`. El artefacto aplica la misma imputación, escala y codificación ajustadas al entrenar.

```bash
curl -sS http://127.0.0.1:8000/predecir \
  -H 'Content-Type: application/json' \
  -d '{
    "edad_anios": 25,
    "valor_actual_eur": 800000,
    "valor_previo_eur": 1000000,
    "desfase_previo_dias": 5,
    "actividad_180d": {"partidos": 0},
    "actividad_365d": {"partidos": 4, "minutos": 240}
  }'
```

Respuesta HTTP 200 observada dentro del contenedor:

```json
{
  "probabilidad_depreciacion": 0.6072585818729519,
  "prediccion": 1,
  "run_id": "297ef16c60944527b77c4b3a7d87d09e",
  "version_modelo": "1"
}
```

La etiqueta 1 indica riesgo de depreciación según el umbral del modelo. Registra el `run_id` junto con cada predicción para poder rastrearla. Para cambiar de versión, mueve el alias, vuelve a exportar y reconstruye la imagen. Consulta [la guía de reversión](docs/despliegue.md#versionado-y-registro). La comprobación y la petición ejecutada están en [el notebook del ejercicio](../../laboratorios/semana-13-sesion-01/Desarrollo/ejercicio3.ipynb).
