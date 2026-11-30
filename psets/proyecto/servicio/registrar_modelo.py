"""Entrena y registra una versión nueva del modelo de Transfermarkt."""

import argparse
import hashlib
from importlib.metadata import version
from time import perf_counter

import mlflow
import mlflow.sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from modelado.pipeline_proyecto import OBJETIVO, VARIABLES, cargar_y_dividir, construir_preparacion
from servicio.registro import NOMBRE_MODELO, RUTA_DATOS, cliente_registro


def registrar(max_leaf_nodes=15, tracking_uri=None):
    cliente_registro(tracking_uri)
    experimento = mlflow.set_experiment(NOMBRE_MODELO)
    ent, prueba, corte, _ = cargar_y_dividir(RUTA_DATOS)
    estimador = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=max_leaf_nodes, learning_rate=0.08,
        l2_regularization=1.0, class_weight="balanced", random_state=42,
    )
    modelo = make_pipeline(construir_preparacion(), estimador)
    with RUTA_DATOS.open("rb") as archivo:
        huella = hashlib.file_digest(archivo, "sha256").hexdigest()
    paquetes = ("scikit-learn", "numpy", "pandas", "scipy", "cloudpickle", "threadpoolctl", "mlflow")
    with mlflow.start_run(
        experiment_id=experimento.experiment_id, run_name=f"Gradient boosting ({max_leaf_nodes} hojas)",
    ) as corrida:
        mlflow.log_params({
            **estimador.get_params(), "corte_prueba": corte.date().isoformat(),
            "margen_dias": 430, "sha256_datos": huella,
            "filas_entrenamiento": len(ent), "filas_prueba": len(prueba),
        })
        with threadpool_limits(limits=2):
            inicio = perf_counter()
            modelo.fit(ent[VARIABLES], ent[OBJETIVO])
            segundos = perf_counter() - inicio
            pred = modelo.predict(prueba[VARIABLES])
        mlflow.log_metrics({
            "balanced_accuracy_prueba": balanced_accuracy_score(prueba[OBJETIVO], pred),
            "segundos_entrenamiento": segundos,
        })
        mlflow.sklearn.log_model(
            modelo, artifact_path="modelo",
            pip_requirements=[f"{paquete}=={version(paquete)}" for paquete in paquetes],
        )
        run_id = corrida.info.run_id
    return mlflow.register_model(
        f"runs:/{run_id}/modelo", NOMBRE_MODELO,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-leaf-nodes", type=int, default=15)
    parser.add_argument("--tracking-uri")
    args = parser.parse_args()
    registrada = registrar(args.max_leaf_nodes, args.tracking_uri)
    print(f"{registrada.name} versión {registrada.version} (run_id {registrada.run_id})")
