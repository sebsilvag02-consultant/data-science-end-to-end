FROM python:3.11-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2

COPY servicio/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY modelado/pipeline_proyecto.py modelado/pipeline_proyecto.py
COPY monitoreo/deriva.py monitoreo/referencia_deriva.json monitoreo/
COPY servicio/api.py servicio/instrumentacion.py servicio/
COPY servicio/modelo.joblib servicio/modelo_version.txt servicio/

EXPOSE 8000
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]
