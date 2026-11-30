"""PSI de edad y posición para la simulación y el servicio."""

import json
from collections import Counter, deque
from pathlib import Path
from threading import Lock

import numpy as np

MINIMO = 0.0001


def proporciones_edad(edades, cortes):
    conteos, _ = np.histogram(edades, bins=[-np.inf, *cortes, np.inf])
    return conteos / len(edades)


def proporciones_posicion(posiciones, categorias):
    conteos = Counter(posiciones)
    conocidas = [conteos[categoria] for categoria in categorias]
    faltantes = conteos[None]
    otras = len(posiciones) - sum(conocidas) - faltantes
    return np.array([*conocidas, faltantes, otras]) / len(posiciones)


def psi(referencia, actual):
    referencia = np.clip(referencia, MINIMO, None)
    actual = np.clip(actual, MINIMO, None)
    return float(np.sum((actual - referencia) * np.log(actual / referencia)))


def construir_referencia(edades, posiciones):
    cuantiles = np.quantile(edades, np.arange(1, 10) / 10)
    cortes = np.unique(cuantiles).tolist()
    categorias = sorted({posicion for posicion in posiciones if posicion is not None})
    return {
        "edad_anios": {"cortes": cortes, "proporciones": proporciones_edad(edades, cortes).tolist()},
        "posicion": {
            "categorias": categorias,
            "proporciones": proporciones_posicion(posiciones, categorias).tolist(),
        },
    }


def medir_psi(referencia, edades, posiciones):
    edad = referencia["edad_anios"]
    posicion = referencia["posicion"]
    return {
        "edad_anios": psi(edad["proporciones"], proporciones_edad(edades, edad["cortes"])),
        "posicion": psi(
            posicion["proporciones"],
            proporciones_posicion(posiciones, posicion["categorias"]),
        ),
    }


class MonitorDeDeriva:
    def __init__(self, referencia, ventana, umbral):
        self.referencia = referencia
        self.edad_posicion = deque(maxlen=ventana)
        self.umbral = umbral
        self.bloqueo = Lock()

    def registrar(self, edad, posicion):
        with self.bloqueo:
            self.edad_posicion.append((edad, posicion))

    def estado(self):
        with self.bloqueo:
            filas = list(self.edad_posicion)
        valores = medir_psi(self.referencia, *zip(*filas)) if filas else {}
        ventana = self.edad_posicion.maxlen
        return {
            "valoraciones_en_ventana": len(filas),
            "ventana": ventana,
            "umbral": self.umbral,
            "psi": {nombre: round(valor, 4) for nombre, valor in valores.items()},
            "alerta": len(filas) == ventana and any(valor > self.umbral for valor in valores.values()),
        }


def cargar_monitor(ruta):
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    return MonitorDeDeriva(datos["referencia"], datos["ventana"], datos["umbral"])
