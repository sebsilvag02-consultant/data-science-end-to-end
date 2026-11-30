"""El monitor de deriva de datos del servicio.

Guarda los ultimos `ventana` viajes que recibio el servicio y compara la
distribucion de distancia_km y de zona_origen con la de entrenamiento
(referencia_deriva.json), con el PSI del notebook del Ejercicio 1.

Despues de resolver, corre python comprobar.py hasta que los cinco pasos
digan OK, y despues python simular_semanas.py.
"""

from collections import Counter
from threading import Lock

import numpy as np

MINIMO = 0.0001


def proporciones_numericas(valores, cortes):
    """Proporcion de los valores en cada casilla. `cortes` son los limites
    interiores: con 9 cortes hay 10 casillas, la primera hasta el primer
    corte y la ultima desde el ultimo, abiertas. Los None no cuentan."""
    validos = [valor for valor in valores if valor is not None]
    conteos, _ = np.histogram(validos, bins=[-np.inf, *cortes, np.inf])
    total = conteos.sum()
    return conteos / total if total else np.zeros(len(conteos))


def proporciones_categoricas(valores, categorias):
    """Proporcion de los valores en cada categoria, en el orden de
    `categorias`. Un valor que no esta en `categorias` no cuenta en ninguna
    casilla, pero si en el total."""
    conteos = Counter(valores)
    total = sum(conteos.values())
    if not total:
        return np.zeros(len(categorias))
    return np.array([conteos[categoria] / total for categoria in categorias])


def psi(referencia, actual):
    """El PSI entre dos listas de proporciones, con MINIMO en las casillas
    vacias, como en el notebook."""
    referencia = np.clip(referencia, MINIMO, None)
    actual = np.clip(actual, MINIMO, None)
    return float(np.sum((actual - referencia) * np.log(actual / referencia)))


class MonitorDeDeriva:
    def __init__(self, referencia, ventana=300, umbral=0.15):
        self.referencia = referencia
        self.ventana = ventana
        self.umbral = umbral
        self.distancias = []
        self.zonas = []
        self._lock = Lock()

    def registrar(self, viaje):
        """Agrega un viaje (un diccionario con distancia_km y zona_origen) y
        deja solo los ultimos `ventana`."""
        distancia = viaje.get("distancia_km")
        zona = viaje["zona_origen"]
        with self._lock:
            self.distancias.append(distancia)
            self.zonas.append(zona)
            if len(self.zonas) > self.ventana:
                del self.distancias[0]
                del self.zonas[0]

    def estado(self):
        """Un diccionario con "viajes_en_ventana", "psi" (un diccionario con
        el PSI de distancia_km y de zona_origen, redondeado a 4 decimales) y
        "alerta": True solo si la ventana esta llena y alguno de los dos PSI
        es mayor que el umbral. Con la ventana vacia, "psi" es un diccionario
        vacio."""
        with self._lock:
            distancias = self.distancias.copy()
            zonas = self.zonas.copy()

        cantidad = len(zonas)
        medidas = {}
        if cantidad:
            ref_distancia = self.referencia["distancia_km"]
            ref_zona = self.referencia["zona_origen"]
            medidas = {
                "distancia_km": psi(
                    ref_distancia["proporciones"],
                    proporciones_numericas(distancias, ref_distancia["cortes"]),
                ),
                "zona_origen": psi(
                    ref_zona["proporciones"],
                    proporciones_categoricas(zonas, ref_zona["categorias"]),
                ),
            }

        return {
            "viajes_en_ventana": cantidad,
            "psi": {feature: round(valor, 4) for feature, valor in medidas.items()},
            "alerta": cantidad == self.ventana and any(
                valor > self.umbral for valor in medidas.values()
            ),
        }
