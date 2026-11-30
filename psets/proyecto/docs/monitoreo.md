# Monitoreo de depreciación en Transfermarkt

El servicio puntúa valoraciones para que el equipo de fichajes priorice revisiones. Cada etiqueta requiere observar el valor aproximadamente un año después. El reporte espera hasta **430 días después del cierre semanal** antes de evaluar su calidad. El plazo es el margen conservador del proyecto y la cobertura muestra qué parte del lote se pudo etiquetar efectivamente.

| Métrica | Tipo | Fuente | Cuándo se conoce | Umbral inicial |
|---|---|---|---|---|
| Peticiones a `POST /predecir` | Sistema | Contador de `/metricas` | Inmediato | Cero peticiones durante un lote programado con entradas |
| Errores de validación (422) | Sistema | Contador de `/metricas` | Inmediato | Más del 2 % por lote |
| Errores de servidor (5xx) | Sistema | Contador de `/metricas` | Inmediato | Al menos un error por lote |
| Latencia p50 y p95 (ms) | Sistema | Últimas 10.000 peticiones por proceso en `/metricas` | Inmediato | p50 mayor de 100 ms o p95 mayor de 250 ms con al menos 100 mediciones |
| Tasa de predicciones positivas | Modelo | JSONL, por semana y versión | Desde la inferencia | Diferencia absoluta mayor de 10 puntos porcentuales frente a la prueba temporal de esa versión con al menos 100 predicciones |
| Cobertura de etiquetas maduras | Modelo | Unión del JSONL con el CSV por jugador y fecha | Después del margen de 430 días | Menos del 80 % de cobertura en una semana madura |
| Balanced accuracy | Modelo | Etiquetas maduras y predicciones por semana y versión | Después del margen y con las dos clases presentes | Caída de más de 0,05 frente a la prueba temporal, con al menos 100 etiquetas, 10 de cada clase y cobertura del 80 % |

Son umbrales propuestos. Para los contadores del sistema se toman diferencias entre el inicio y el cierre del lote, ya que se acumulan mientras vive el proceso. La latencia mide el tiempo hasta que el middleware obtiene la respuesta de cada petición. La balanced accuracy se calcula sobre las valoraciones con etiqueta. Si una semana madura tiene poca cobertura o una sola clase, se investiga la cobertura antes de interpretar el desempeño.

El cliente de producción envía `jugador_id` y `fecha_valoracion` juntos para permitir la unión posterior. El servicio admite peticiones antiguas sin ambas claves, que el reporte cuenta en `sin_clave` y agrupa por semana de inferencia. Para cada jugador y fecha se conserva la última predicción por versión. El servicio escribe en `monitoreo/predicciones.jsonl` por defecto. En Docker, monta un volumen en `/app/monitoreo` para conservar el archivo al reemplazar el contenedor. También se puede configurar la ruta mediante `RUTA_REGISTRO_PREDICCIONES`.

Desde `psets/proyecto/`, ejecuta el reporte con la verdad disponible a la fecha de corte. Para reproducir el ejercicio retrospectivo se usa el CSV etiquetado del laboratorio:

```bash
python -m monitoreo.desempeno --etiquetas ../../laboratorios/semana-08-sesion-02/transfermarkt-datasets/modelo_etiquetado.csv
```

Antes de tener etiquetas, la tasa de positivos alerta si cambió el volumen de valoraciones enviadas a revisión. Una tasa constante puede coexistir con más falsos negativos, por ejemplo si cambia la relación entre la actividad de los jugadores y la depreciación. El servicio podría seguir devolviendo HTTP 200 con latencia habitual mientras cae la balanced accuracy. La evidencia de la simulación está en el [notebook del ejercicio](../../../laboratorios/semana-13-sesion-02/Desarrollo/ejercicio3.ipynb).

## Deriva

El servicio expone `GET /deriva`. La ventana contiene las últimas **215 predicciones exitosas** del proceso. Se mide el PSI de edad por deciles y el de posición por categoría respecto a una referencia del 30 % de la prueba temporal. La referencia y el umbral se guardan en [referencia_deriva.json](../monitoreo/referencia_deriva.json). Para regenerarlos, ejecuta el [notebook de deriva](../../../laboratorios/semana-14-sesion-01/Desarrollo/ejercicio3.ipynb). Si regeneras la referencia, reinicia el servicio para cargarla.

Resultados promedio de 200 ventanas por escenario:

| Escenario | PSI de edad | PSI de posición | Balanced accuracy | Ventanas con alerta |
|---|---:|---:|---:|---:|
| Normal | 0,0442 | 0,0137 | 0,7017 | 2 % |
| Deriva de datos, mayor peso de defensores de 30 años o más | 0,3253 | 0,1775 | 0,6920 | 100 % |
| Deriva conceptual, pérdida hipotética de demanda sub-25 | 0,0442 | 0,0137 | 0,4664 | 2 % |

Se activa la alerta cuando la ventana está completa y cualquiera de los dos PSI supera **0,10**. Fue el menor umbral probado que mantuvo las falsas alarmas simuladas en un máximo del 5 % y detectó al menos el 90 % de la deriva de datos simulada. Una referencia aleatoria de la prueba temporal aísla el efecto de la simulación. Las tasas de detección y falsas alarmas corresponden a esos escenarios y deben volver a estimarse con lotes reales.

La alerta reacciona a cambios en las distribuciones marginales de edad o posición. En la simulación conceptual, cambiaron las etiquetas de parte de los jugadores sub-25 y las entradas se conservaron. El PSI se mantuvo igual al de las ventanas normales mientras cayó la balanced accuracy. Una alerta con calidad estable amerita verificar la fuente, revisar los segmentos que cambiaron y observar el desempeño cuando maduren sus etiquetas antes de decidir un reentrenamiento.
