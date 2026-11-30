"""API de inferencia de depreciación de Transfermarkt."""

from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Annotated
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from modelado.pipeline_proyecto import calcular_variables
from monitoreo.deriva import cargar_monitor
from servicio.instrumentacion import Metricas, guardar_prediccion

RUTA_MODELO = Path(__file__).with_name("modelo.joblib")
RUTA_VERSION = Path(__file__).with_name("modelo_version.txt")
RUTA_DERIVA = Path(__file__).parent.parent / "monitoreo/referencia_deriva.json"
app = FastAPI(title="Riesgo de depreciación en Transfermarkt")
app.state.metricas = Metricas()
app.state.deriva = cargar_monitor(RUTA_DERIVA) if RUTA_DERIVA.is_file() else None


@app.middleware("http")
async def medir_prediccion(request: Request, call_next):
    if request.method != "POST" or request.url.path != "/predecir":
        return await call_next(request)
    inicio = perf_counter()
    codigo = 500
    try:
        respuesta = await call_next(request)
        codigo = respuesta.status_code
        return respuesta
    finally:
        request.app.state.metricas.registrar(codigo, (perf_counter() - inicio) * 1000)


@app.get("/deriva")
def ver_deriva(request: Request):
    monitor = request.app.state.deriva
    if monitor is None:
        raise HTTPException(status_code=503, detail="Referencia de deriva sin generar")
    return monitor.estado()


@app.get("/metricas")
def ver_metricas(request: Request):
    return request.app.state.metricas.resumen()

NoNegativo = Annotated[int, Field(ge=0)]


class Actividad(BaseModel):
    model_config = ConfigDict(extra="forbid")

    partidos: NoNegativo
    minutos: NoNegativo | None = None
    goles: NoNegativo | None = None
    asistencias: NoNegativo | None = None


class Valoracion(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    jugador_id: Annotated[int, Field(gt=0)] | None = None
    fecha_valoracion: date | None = None
    edad_anios: Annotated[float, Field(gt=0)]
    altura_cm: Annotated[float, Field(gt=0)] | None = None
    pie: str | None = None
    posicion: str | None = None
    subposicion: str | None = None
    competicion: str | None = None
    valor_actual_eur: Annotated[float, Field(gt=0)]
    valor_previo_eur: Annotated[float, Field(gt=0)] | None = None
    desfase_previo_dias: int | None = None
    actividad_180d: Actividad
    actividad_365d: Actividad

    @model_validator(mode="after")
    def comprobar_valoracion_previa(self):
        if (self.jugador_id is None) != (self.fecha_valoracion is None):
            raise ValueError("El jugador y la fecha de valoración deben indicarse juntos")
        if (self.valor_previo_eur is None) != (self.desfase_previo_dias is None):
            raise ValueError("El valor previo y su desfase deben indicarse juntos")
        return self


class Prediccion(BaseModel):
    id_prediccion: str
    probabilidad_depreciacion: float
    prediccion: int
    run_id: str | None
    version_modelo: str | None


@lru_cache(maxsize=1)
def cargar_modelo():
    modelo = joblib.load(RUTA_MODELO)
    version = RUTA_VERSION.read_text(encoding="utf-8").strip()
    if version != getattr(modelo, "version_modelo", None):
        raise RuntimeError("El artefacto y el archivo de versión no coinciden")
    return modelo


def obtener_modelo():
    if not (RUTA_MODELO.is_file() and RUTA_VERSION.is_file()):
        return None
    return cargar_modelo()


@app.get("/salud")
def salud(modelo=Depends(obtener_modelo)):
    return {
        "estado": "ok",
        "modelo_cargado": modelo is not None,
        "run_id": getattr(modelo, "run_id_mlflow", None),
        "version_modelo": getattr(modelo, "version_modelo", None),
    }


@app.post("/predecir", response_model=Prediccion)
def predecir(entrada: Valoracion, request: Request, modelo=Depends(obtener_modelo)):
    if modelo is None:
        raise HTTPException(status_code=503, detail="Modelo sin exportar")

    fila = {
        "EDAD_ANIOS": entrada.edad_anios,
        "HEIGHT_IN_CM": entrada.altura_cm,
        "FOOT": entrada.pie,
        "POSITION": entrada.posicion,
        "SUB_POSITION": entrada.subposicion,
        "COMPETITION_ID": entrada.competicion,
        "MARKET_VALUE_IN_EUR": entrada.valor_actual_eur,
        "VALOR_PREVIO_12M_EUR": entrada.valor_previo_eur,
        "DESFASE_PREVIO_12M_DIAS": entrada.desfase_previo_dias,
    }
    for dias, actividad in ((180, entrada.actividad_180d), (365, entrada.actividad_365d)):
        fila[f"PARTIDOS_{dias}D"] = actividad.partidos
        fila[f"MINUTES_PLAYED_{dias}D"] = actividad.minutos
        fila[f"GOALS_{dias}D"] = actividad.goles
        fila[f"ASSISTS_{dias}D"] = actividad.asistencias

    # El imputador entrenó con NaN para los datos faltantes.
    datos = pd.DataFrame([{clave: valor if valor is not None else float("nan") for clave, valor in fila.items()}])
    variables = calcular_variables(datos)
    probabilidad = float(modelo.predict_proba(variables)[0, 1])
    salida = Prediccion(
        id_prediccion=uuid4().hex,
        probabilidad_depreciacion=probabilidad,
        prediccion=int(probabilidad > 0.5),
        run_id=getattr(modelo, "run_id_mlflow", None),
        version_modelo=modelo.version_modelo,
    )
    guardar_prediccion({
        "id_prediccion": salida.id_prediccion,
        "momento": datetime.now(timezone.utc).isoformat(),
        "version_modelo": salida.version_modelo,
        "entrada": entrada.model_dump(mode="json"),
        "salida": salida.model_dump(mode="json"),
    })
    monitor = request.app.state.deriva
    if monitor is not None:
        monitor.registrar(entrada.edad_anios, entrada.posicion)
    return salida
