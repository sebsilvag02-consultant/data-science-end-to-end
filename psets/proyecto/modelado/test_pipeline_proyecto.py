"""Pruebas del pipeline de Transfermarkt con datos sintéticos."""

import numpy as np
import pandas as pd

from modelado.pipeline_proyecto import (
    CATEGORICAS,
    NUMERICAS,
    OBJETIVO,
    VARIABLES,
    YA_LISTAS,
    cargar_y_dividir,
    construir_preparacion,
)


def datos_minimos():
    return pd.DataFrame({
        **{columna: [1.0, 3.0, 5.0] for columna in NUMERICAS},
        **{columna: ["a", "b", "a"] for columna in CATEGORICAS},
        **{columna: [0, 1, 1] for columna in YA_LISTAS},
    })


def test_preparacion_excluye_objetivo_e_identificadores():
    datos = datos_minimos().assign(
        **{OBJETIVO: [0, 1, 0], "PLAYER_ID": [10, 20, 30], "CLUB_ID": [3, 3, 4]},
    )
    preparar = construir_preparacion()
    np.testing.assert_array_equal(
        preparar.fit_transform(datos),
        preparar.transform(datos[VARIABLES]),
    )
    assert OBJETIVO not in VARIABLES
    assert {"PLAYER_ID", "CLUB_ID"}.isdisjoint(VARIABLES)


def test_preparacion_acepta_categoria_desconocida():
    datos = datos_minimos()
    preparar = construir_preparacion().fit(datos.iloc[:2])
    nuevo = datos.iloc[[2]].assign(COMPETITION_ID="sin_historial")
    resultado = preparar.transform(nuevo)
    columnas = preparar.get_feature_names_out()
    competencia = np.char.startswith(columnas.astype(str), "categoricas__COMPETITION_ID_")
    assert competencia.sum() == 2
    assert resultado.shape == (1, len(columnas))
    assert np.isfinite(resultado).all()
    np.testing.assert_array_equal(resultado[0, competencia], [0.0, 0.0])


def test_imputacion_usa_solo_mediana_de_entrenamiento():
    datos = datos_minimos()
    preparar = construir_preparacion().fit(datos.iloc[:2])
    nuevos = datos.iloc[[2, 2]].assign(EDAD_ANIOS=[np.nan, 100.0])
    matriz = preparar.transform(nuevos)
    edad = preparar.get_feature_names_out().tolist().index("numericas__EDAD_ANIOS")
    # La mediana de 1 y 3 es 2, que se transforma en 0 al centrar.
    assert matriz[0, edad] == 0.0


def test_division_temporal_deja_margen_para_la_etiqueta(monkeypatch):
    fechas = pd.date_range("2020-01-01", periods=11, freq="180D")
    datos = pd.DataFrame({
        **{columna: 1 for columna in VARIABLES},
        OBJETIVO: [0, 1] * 5 + [0],
        "VALUATION_DATE": fechas[::-1],
    })

    def leer_datos_sinteticos(ruta, *, usecols):
        return datos[usecols].copy()

    monkeypatch.setattr(pd, "read_csv", leer_datos_sinteticos)
    entrenamiento, prueba, corte, total = cargar_y_dividir("datos_sinteticos.csv")
    assert total == 11
    assert corte == fechas[8]
    assert entrenamiento.index.tolist() == [5, 6, 7, 8, 9, 10]
    assert prueba.index.tolist() == [0, 1, 2]
    assert entrenamiento["VALUATION_DATE"].max() < corte - pd.Timedelta(days=430)
