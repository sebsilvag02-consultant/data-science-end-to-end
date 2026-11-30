"""Variables, preparación y división temporal del modelo de Transfermarkt."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OBJETIVO = "TARGET_DEPRECIACION_40"
NUMERICAS = [
    "EDAD_ANIOS", "HEIGHT_IN_CM", "MARKET_VALUE_IN_EUR",
    "VALOR_PREVIO_12M_EUR", "VARIACION_PREVIA_12M_PCT", "DESFASE_PREVIO_12M_DIAS",
    "PARTIDOS_180D", "MINUTES_PLAYED_180D", "GOALS_180D", "ASSISTS_180D",
    "PARTIDOS_365D", "MINUTES_PLAYED_365D", "GOALS_365D", "ASSISTS_365D",
]
CATEGORICAS = ["FOOT", "POSITION", "SUB_POSITION", "COMPETITION_ID"]
YA_LISTAS = ["TIENE_PARTIDOS_180D", "TIENE_PARTIDOS_365D"]
VARIABLES = NUMERICAS + CATEGORICAS + YA_LISTAS


def calcular_variables(datos):
    """Deriva la variación de valor y los dos indicadores de actividad."""
    variables = datos.copy()
    valor_previo = variables["VALOR_PREVIO_12M_EUR"]
    variables["VARIACION_PREVIA_12M_PCT"] = (
        variables["MARKET_VALUE_IN_EUR"].div(valor_previo.where(valor_previo > 0)).sub(1).mul(100)
    )
    for dias in (180, 365):
        variables[f"TIENE_PARTIDOS_{dias}D"] = variables[f"PARTIDOS_{dias}D"].gt(0).astype(int)
    return variables[VARIABLES]


def cargar_y_dividir(ruta):
    datos = pd.read_csv(ruta, usecols=["VALUATION_DATE", OBJETIVO, *VARIABLES])
    datos[VARIABLES] = calcular_variables(datos)
    fechas = pd.to_datetime(datos["VALUATION_DATE"])
    corte = fechas.quantile(0.8)
    entrenamiento = fechas < corte - pd.Timedelta(days=430)
    prueba = fechas >= corte
    return datos.loc[entrenamiento], datos.loc[prueba], corte, len(datos)


def construir_preparacion():
    return ColumnTransformer([
        ("numericas", make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
        ), NUMERICAS),
        ("categoricas", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), CATEGORICAS),
        ("ya_listas", "passthrough", YA_LISTAS),
    ])
