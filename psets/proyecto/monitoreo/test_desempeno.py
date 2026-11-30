import pandas as pd

from modelado.pipeline_proyecto import OBJETIVO
from monitoreo.desempeno import evaluar


def test_desempeno_separa_versiones_y_espera_etiquetas_maduras():
    def registro(jugador, fecha, version, prediccion, segundo=0):
        return {
            "version_modelo": version,
            "momento": f"2026-02-01T00:00:0{segundo}+00:00",
            "entrada": {"jugador_id": jugador, "fecha_valoracion": fecha},
            "salida": {"prediccion": prediccion},
        }

    predicciones = [
        registro(1, "2024-12-09", "1", 0),
        registro(1, "2024-12-09", "1", 1, segundo=1),
        registro(2, "2024-12-10", "1", 0),
        registro(1, "2024-12-09", "2", 0),
        registro(3, "2025-06-02", "1", 1),
    ]
    etiquetas = pd.DataFrame({
        "PLAYER_ID": [1, 2, 3],
        "VALUATION_DATE": ["2024-12-09", "2024-12-10", "2025-06-02"],
        OBJETIVO: [1, 0, 1],
    })
    tabla = evaluar(predicciones, etiquetas, "2026-03-01").set_index(["semana", "version_modelo"])
    madura = tabla.loc[("2024-12-09", "1")]
    assert madura["predicciones"] == 2
    assert madura["balanced_accuracy"] == 1
    assert pd.isna(tabla.loc[("2024-12-09", "2"), "balanced_accuracy"])
    reciente = tabla.loc[("2025-06-02", "1")]
    assert reciente["etiquetas"] == 0
    assert reciente["tasa_predicha"] == 1
    assert pd.isna(reciente["balanced_accuracy"])
