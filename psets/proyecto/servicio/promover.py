"""Asigna el alias produccion a una versión de Transfermarkt."""

import argparse

from servicio.registro import ALIAS_PRODUCCION, NOMBRE_MODELO, cliente_registro


def promover(version, motivo, tracking_uri=None):
    cliente = cliente_registro(tracking_uri)
    version = str(version)
    cliente.get_model_version(NOMBRE_MODELO, version)
    cliente.set_model_version_tag(NOMBRE_MODELO, version, "motivo_ultima_promocion", motivo)
    cliente.set_registered_model_alias(NOMBRE_MODELO, ALIAS_PRODUCCION, version)
    return cliente.get_model_version_by_alias(NOMBRE_MODELO, ALIAS_PRODUCCION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int)
    parser.add_argument("--motivo", required=True)
    parser.add_argument("--tracking-uri")
    args = parser.parse_args()
    activa = promover(args.version, args.motivo, args.tracking_uri)
    print(f"{activa.name}@{ALIAS_PRODUCCION} apunta a la versión {activa.version}")
