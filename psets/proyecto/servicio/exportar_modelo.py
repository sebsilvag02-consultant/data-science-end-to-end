"""Exporta el modelo señalado por el alias produccion y su versión."""

import argparse
from tempfile import TemporaryDirectory
from pathlib import Path

import joblib
import mlflow.sklearn

from servicio.registro import ALIAS_PRODUCCION, CARPETA_SERVICIO, NOMBRE_MODELO, cliente_registro


def exportar(tracking_uri=None):
    cliente = cliente_registro(tracking_uri)
    activa = cliente.get_model_version_by_alias(NOMBRE_MODELO, ALIAS_PRODUCCION)
    version = str(activa.version)
    modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE_MODELO}/{version}")
    modelo.run_id_mlflow = activa.run_id
    modelo.version_modelo = version

    ruta = CARPETA_SERVICIO / "modelo.joblib"
    ruta_version = CARPETA_SERVICIO / "modelo_version.txt"
    with TemporaryDirectory(dir=CARPETA_SERVICIO) as directorio:
        temporal = Path(directorio)
        archivo = temporal / ruta.name
        metadata = temporal / ruta_version.name
        joblib.dump(modelo, archivo)
        metadata.write_text(f"{version}\n", encoding="utf-8")
        archivo.replace(ruta)
        metadata.replace(ruta_version)
    return ruta, activa.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri")
    args = parser.parse_args()
    ruta, _ = exportar(args.tracking_uri)
    version = ruta.with_name("modelo_version.txt").read_text(encoding="utf-8").strip()
    print(f"{NOMBRE_MODELO} versión {version} exportada a {ruta}")
