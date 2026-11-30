"""Métricas del proceso y registro de inferencias."""

import json
import os
from collections import deque
from pathlib import Path
from threading import Lock

import numpy as np

RUTA_PREDETERMINADA = Path(__file__).resolve().parents[1] / "monitoreo/predicciones.jsonl"
_bloqueo_registro = Lock()


class Metricas:
    def __init__(self):
        self.peticiones = 0
        self.errores_validacion = 0
        self.errores_servidor = 0
        self.latencias = deque(maxlen=10_000)
        self.bloqueo = Lock()

    def registrar(self, codigo, latencia_ms):
        with self.bloqueo:
            self.peticiones += 1
            self.errores_validacion += codigo == 422
            self.errores_servidor += 500 <= codigo < 600
            self.latencias.append(latencia_ms)

    def resumen(self):
        with self.bloqueo:
            p50, p95 = np.percentile(self.latencias, [50, 95]) if self.latencias else (None, None)
            return {
                "peticiones": self.peticiones,
                "errores_validacion": self.errores_validacion,
                "errores_servidor": self.errores_servidor,
                "latencia_p50_ms": None if p50 is None else round(float(p50), 3),
                "latencia_p95_ms": None if p95 is None else round(float(p95), 3),
            }


def guardar_prediccion(registro):
    ruta = Path(os.environ.get("RUTA_REGISTRO_PREDICCIONES") or RUTA_PREDETERMINADA)
    linea = json.dumps(registro, ensure_ascii=False, allow_nan=False)
    with _bloqueo_registro:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with ruta.open("a", encoding="utf-8") as archivo:
            archivo.write(linea + "\n")
