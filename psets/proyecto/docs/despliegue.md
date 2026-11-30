# Despliegue del modelo de depreciación de futbolistas

**Decisión.** Ejecutar gradient boosting por lotes cada noche. El equipo de análisis de fichajes usa la probabilidad de caída de al menos el 40 % en aproximadamente un año para priorizar qué jugadores revisar. La puntuación debe estar disponible en un máximo de **24 horas** desde que estén listas la valoración y sus variables. Este es el plazo operativo propuesto.

**Volumen y cobertura.** Las entradas del lote son las valoraciones nuevas del catálogo de jugadores observado. El conjunto de entrada se conoce al cierre de cada día. El CSV histórico contiene 450.078 valoraciones de 37.562 jugadores. En sus últimos 30 días observados aparecen 215 valoraciones de 214 jugadores. El máximo histórico fue 8.940 valoraciones en un día. Son cifras de referencia de un CSV con etiquetas maduras. El volumen de producción se medirá sobre la fuente de valoraciones nuevas.

**Datos y salida.** Por valoración, el pipeline necesita edad, altura, pie, posición, competición, valor de mercado actual y previo y los indicadores de actividad acumulada en 180 y 365 días. El lote espera a que llegue el cierre diario de las fuentes y calcula las ventanas usando solo información disponible hasta la fecha de valoración. El objetivo futuro se necesita para evaluar o reentrenar. La tabla de salida guarda jugador, fecha de valoración, probabilidad de depreciación y versión del modelo. El equipo consulta esa tabla al preparar su lista de revisión.

**Modalidad en línea.** El patrón descartado daría una respuesta inmediata ante consultas y novedades intradía. Con el lote se acepta esperar al siguiente corte para puntuar jugadores nuevos o valoraciones recién publicadas. Para esta decisión de revisión diaria, atender consultas en tiempo real requeriría mantener disponibles el servicio y sus variables con una latencia más estricta.

## Versionado y registro

El modelo registrado se llama `transfermarkt-depreciacion`. En la ejecución de referencia, el alias `produccion` apunta a la **versión 1** (`run_id` `297ef16c60944527b77c4b3a7d87d09e`), con **0,698477** de balanced accuracy en la prueba temporal. La versión 2, con un máximo de 31 hojas por árbol, obtuvo **0,696605**.

La persona responsable del modelo aprueba el cambio. Se compara la balanced accuracy de las candidatas con la versión activa sobre el mismo CSV y el mismo corte temporal. Una candidata debe superar el resultado de la versión activa. En el primer despliegue se elige la mejor de las versiones probadas. MLflow registra los hiperparámetros y las métricas en la corrida, y el script de promoción registra la justificación en `motivo_ultima_promocion` y actualiza el alias. El [notebook](../../../laboratorios/semana-13-sesion-01/Desarrollo/ejercicio3.ipynb) conserva la comparación.

Para revertir un cambio, identifica el número de la versión que se servía antes. Por ejemplo, si después de desplegar otra versión hay que volver a la versión 1, ejecuta desde `psets/proyecto/`:

```bash
python -m servicio.promover 1 --motivo "Reversión a la versión previamente validada"
python -m servicio.exportar_modelo
docker build -f servicio/Dockerfile -t transfermarkt-depreciacion .
docker run --rm -p 127.0.0.1:8000:8000 transfermarkt-depreciacion
```

Reemplaza el contenedor anterior con el construido y comprueba en `/salud` y una predicción que `version_modelo` coincide con la versión elegida. El contenedor lee `modelo_version.txt` y contrasta ese número con el artefacto local. Por eso puede identificar la versión aunque se ejecute sin conexión a MLflow. Mover el alias en el registro requiere volver a exportar e instalar la imagen para que el servicio cargue esa versión.
