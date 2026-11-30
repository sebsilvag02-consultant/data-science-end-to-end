import json
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient

from monitoreo.deriva import MonitorDeDeriva
from servicio.api import app, obtener_modelo
from servicio.instrumentacion import Metricas


class ModeloDePrueba:
    run_id_mlflow = "corrida-pruebas"
    version_modelo = "7"

    def predict_proba(self, datos):
        self.datos = datos
        return np.array([[0.25, 0.75]])


@pytest.fixture
def cliente(monkeypatch, tmp_path):
    monkeypatch.setenv("RUTA_REGISTRO_PREDICCIONES", str(tmp_path / "predicciones.jsonl"))
    monkeypatch.setattr(app.state, "metricas", Metricas())
    monkeypatch.setattr(app.state, "deriva", None)
    modelo = ModeloDePrueba()
    app.dependency_overrides[obtener_modelo] = lambda: modelo
    try:
        yield TestClient(app, raise_server_exceptions=False), modelo
    finally:
        del app.dependency_overrides[obtener_modelo]


@pytest.fixture
def valoracion():
    return {
        "edad_anios": 25,
        "valor_actual_eur": 800_000,
        "valor_previo_eur": 1_000_000,
        "desfase_previo_dias": 5,
        "actividad_180d": {"partidos": 0},
        "actividad_365d": {"partidos": 4, "minutos": 240},
    }


def test_salud(cliente):
    http, _ = cliente
    respuesta = http.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {
        "estado": "ok", "modelo_cargado": True, "run_id": "corrida-pruebas", "version_modelo": "7",
    }


def test_prediccion_valida_calcula_variables(cliente, valoracion):
    http, modelo = cliente
    respuesta = http.post("/predecir", json=valoracion)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert UUID(cuerpo.pop("id_prediccion"))
    assert cuerpo == {
        "probabilidad_depreciacion": 0.75, "prediccion": 1, "run_id": "corrida-pruebas", "version_modelo": "7",
    }
    fila = modelo.datos.iloc[0]
    assert fila["VARIACION_PREVIA_12M_PCT"] == pytest.approx(-20)
    assert fila["TIENE_PARTIDOS_180D"] == 0
    assert fila["TIENE_PARTIDOS_365D"] == 1
    assert np.isnan(fila["MINUTES_PLAYED_180D"])


def test_entrada_invalida(cliente, valoracion):
    http, _ = cliente
    respuesta = http.post("/predecir", json={**valoracion, "valor_actual_eur": -1})
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"][0]["loc"] == ["body", "valor_actual_eur"]


def test_prediccion_queda_en_el_registro(cliente, valoracion, tmp_path):
    http, _ = cliente
    entrada = {**valoracion, "jugador_id": 123, "fecha_valoracion": "2024-12-09"}
    respuesta = http.post("/predecir", json=entrada)
    assert respuesta.status_code == 200
    lineas = (tmp_path / "predicciones.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 1
    registro = json.loads(lineas[0])
    assert registro["id_prediccion"] == respuesta.json()["id_prediccion"]
    assert registro["momento"].endswith("+00:00")
    assert registro["version_modelo"] == "7"
    assert registro["entrada"]["jugador_id"] == 123
    assert registro["entrada"]["fecha_valoracion"] == "2024-12-09"
    assert registro["salida"] == respuesta.json()


def test_metricas_separa_validacion_y_servidor(cliente, valoracion, monkeypatch, tmp_path):
    http, modelo = cliente
    assert http.post("/predecir", json=valoracion).status_code == 200
    assert http.post("/predecir", json={**valoracion, "valor_actual_eur": -1}).status_code == 422

    def fallar(_):
        raise RuntimeError("Fallo simulado de inferencia")

    monkeypatch.setattr(modelo, "predict_proba", fallar)
    assert http.post("/predecir", json=valoracion).status_code == 500
    metricas = http.get("/metricas").json()
    assert metricas["peticiones"] == 3
    assert metricas["errores_validacion"] == metricas["errores_servidor"] == 1
    assert 0 <= metricas["latencia_p50_ms"] <= metricas["latencia_p95_ms"]
    assert http.get("/metricas").json() == metricas
    assert len((tmp_path / "predicciones.jsonl").read_text().splitlines()) == 1


def test_deriva_alerta_con_ventana_alejada(cliente, valoracion, monkeypatch):
    referencia = {
        "edad_anios": {"cortes": [25], "proporciones": [0.8, 0.2]},
        "posicion": {"categorias": ["Attack"], "proporciones": [0.95, 0.05, 0.0]},
    }
    monkeypatch.setattr(app.state, "deriva", MonitorDeDeriva(referencia, ventana=3, umbral=0.15))
    http, _ = cliente
    assert http.get("/deriva").json()["psi"] == {}
    entrada = {**valoracion, "edad_anios": 35, "posicion": "Defender"}
    for _ in range(2):
        assert http.post("/predecir", json=entrada).status_code == 200
    assert http.get("/deriva").json()["alerta"] is False
    assert http.post("/predecir", json=entrada).status_code == 200
    estado = http.get("/deriva").json()
    assert estado["valoraciones_en_ventana"] == 3
    assert estado["alerta"] is True
    assert all(valor > 0.15 for valor in estado["psi"].values())
