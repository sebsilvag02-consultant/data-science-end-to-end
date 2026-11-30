"""Configuración del registro de Transfermarkt."""

import os
from pathlib import Path

import mlflow

CARPETA_SERVICIO = Path(__file__).resolve().parent
LABORATORIOS = CARPETA_SERVICIO.parents[2] / "laboratorios"
NOMBRE_MODELO = "transfermarkt-depreciacion"
ALIAS_PRODUCCION = "produccion"
RUTA_DATOS = LABORATORIOS / "semana-08-sesion-02/transfermarkt-datasets/modelo_etiquetado.csv"


def cliente_registro(tracking_uri=None):
    uri = (
        tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
        or (LABORATORIOS / "semana-11-sesion-01/Desarrollo/mlruns").as_uri()
    )
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
