"""Calcula señales semanales por versión con predicciones JSONL y etiquetas CSV."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from modelado.pipeline_proyecto import OBJETIVO

MARGEN_DIAS = 430
LLAVES = ["jugador_id", "fecha_valoracion"]
COLUMNAS = [
    "semana", "version_modelo", "predicciones", "sin_clave", "tasa_predicha",
    "semana_madura", "etiquetas", "cobertura", "positivas", "negativas", "balanced_accuracy",
]


def leer_predicciones(ruta):
    with Path(ruta).open(encoding="utf-8") as archivo:
        for linea in archivo:
            if linea.strip():
                yield json.loads(linea)


def evaluar(registros, etiquetas, hoy):
    filas = pd.DataFrame.from_records(
        ({
            "version_modelo": registro["version_modelo"],
            "momento": registro["momento"],
            "jugador_id": registro["entrada"].get("jugador_id"),
            "fecha_valoracion": registro["entrada"].get("fecha_valoracion"),
            "prediccion": registro["salida"]["prediccion"],
        } for registro in registros)
    )
    if filas.empty:
        return pd.DataFrame(columns=COLUMNAS)

    filas["fecha_valoracion"] = pd.to_datetime(filas["fecha_valoracion"]).dt.normalize()
    filas["jugador_id"] = filas["jugador_id"].astype("Int64")
    filas["momento"] = pd.to_datetime(filas["momento"], utc=True).dt.tz_localize(None)
    filas["tiene_clave"] = filas[LLAVES].notna().all(axis=1)
    con_clave = filas.loc[filas["tiene_clave"]].sort_values("momento", kind="stable")
    con_clave = con_clave.drop_duplicates(["version_modelo", *LLAVES], keep="last")
    filas = pd.concat([con_clave, filas.loc[~filas["tiene_clave"]]], ignore_index=True)
    fecha_cohorte = filas["fecha_valoracion"].fillna(filas["momento"])
    filas["semana"] = fecha_cohorte.dt.to_period("W-SUN").dt.start_time

    verdad = etiquetas[["PLAYER_ID", "VALUATION_DATE", OBJETIVO]].dropna().rename(columns={
        "PLAYER_ID": "jugador_id", "VALUATION_DATE": "fecha_valoracion",
    })
    verdad["fecha_valoracion"] = pd.to_datetime(verdad["fecha_valoracion"]).dt.normalize()
    unidas = filas.merge(verdad, on=LLAVES, how="left", validate="many_to_one")
    resultados = []
    for (semana, version), grupo in unidas.groupby(["semana", "version_modelo"], dropna=False):
        madura = semana + pd.Timedelta(days=6 + MARGEN_DIAS) <= pd.Timestamp(hoy).normalize()
        conocidas = grupo.loc[grupo[OBJETIVO].notna()] if madura else grupo.iloc[:0]
        positivas = conocidas[OBJETIVO].eq(1).sum()
        negativas = conocidas[OBJETIVO].eq(0).sum()
        puntaje = (
            balanced_accuracy_score(conocidas[OBJETIVO], conocidas["prediccion"])
            if positivas and negativas else None
        )
        resultados.append({
            "semana": semana.date().isoformat(),
            "version_modelo": version,
            "predicciones": len(grupo),
            "sin_clave": int((~grupo["tiene_clave"]).sum()),
            "tasa_predicha": grupo["prediccion"].mean(),
            "semana_madura": madura,
            "etiquetas": len(conocidas),
            "cobertura": len(conocidas) / len(grupo) if madura else None,
            "positivas": positivas,
            "negativas": negativas,
            "balanced_accuracy": puntaje,
        })
    return pd.DataFrame(resultados, columns=COLUMNAS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predicciones", type=Path, default=Path("monitoreo/predicciones.jsonl"))
    parser.add_argument("--etiquetas", type=Path, required=True)
    parser.add_argument("--hoy", default=datetime.now(timezone.utc).date().isoformat())
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    etiquetas = pd.read_csv(args.etiquetas, usecols=["PLAYER_ID", "VALUATION_DATE", OBJETIVO])
    resultado = evaluar(leer_predicciones(args.predicciones), etiquetas, args.hoy)
    if args.salida:
        resultado.to_csv(args.salida, index=False)
    print(resultado.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
