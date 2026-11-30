"""Ejercicio 1: los resultados de noviembre, para dos audiencias.

tarifas_noviembre.csv tiene los 1156 viajes de noviembre del monitoreo de
la Semana 13: la tarifa que estimo la version 1 del modelo, la que se
cobro, y si el viaje tenia tarifa fija. Este script calcula el resumen por
semana y dibuja dos graficos con los mismos datos: uno para el equipo de
datos (grafico_tecnico.png) y otro para la gerencia (grafico_ejecutivo.png).

    python graficos_tarifa.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MAE_PRUEBA = 1.17

viajes = pd.read_csv("tarifas_noviembre.csv")
viajes["semana"] = pd.to_datetime(viajes["fecha_hora_inicio"]).dt.to_period("W").dt.start_time.dt.strftime("%d/%m")
viajes["error"] = (viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]).abs()
viajes["diferencia"] = viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]

viajes["pagan_20_mas"] = viajes["tarifa_cobrada"] > 1.20 * viajes["tarifa_estimada"]
resumen = viajes.groupby("semana").agg(
    viajes=("error", "size"),
    mae=("error", "mean"),
    pagan_20_mas=("pagan_20_mas", "mean"),
    diferencia=("diferencia", "mean"),
).round(3)
print(resumen.to_string())

# El grafico tecnico: el MAE por semana, separado por tipo de tarifa, con
# el MAE de prueba como referencia.
por_tipo = viajes.groupby(["semana", "es_tarifa_fija"])["error"].mean().unstack()
por_tipo.columns = ["Taximetro", "Tarifa fija"]
figura, eje = plt.subplots(figsize=(7, 4))
por_tipo.plot(kind="bar", ax=eje, rot=0)
eje.axhline(MAE_PRUEBA, color="0.25", linestyle=":", label=f"MAE en prueba ({MAE_PRUEBA:.2f} USD)")
eje.set(
    title="Error absoluto medio semanal por tipo de tarifa",
    xlabel="Inicio de semana (día/mes)",
    ylabel="MAE (USD)",
)
eje.legend()
figura.tight_layout()
figura.savefig("grafico_tecnico.png", dpi=150)

# El grafico ejecutivo: una sola serie, con el mensaje en el titulo.
figura, eje = plt.subplots(figsize=(7, 4))
porcentaje = resumen["pagan_20_mas"] * 100
colores = ["#758397"] * len(porcentaje)
colores[-2:] = ["#b54a22"] * min(2, len(porcentaje))
barras = eje.bar(porcentaje.index, porcentaje, color=colores)
eje.bar_label(barras, labels=[f"{valor:.1f} %" for valor in porcentaje], padding=4)
eje.margins(y=0.15)
eje.set(
    title="Más pasajeros superaron la tarifa estimada\npor más de un 20 % al final de noviembre",
    xlabel="Inicio de semana (día/mes)",
    ylabel="Porcentaje de viajes",
)
figura.tight_layout()
figura.savefig("grafico_ejecutivo.png", dpi=150)
print("Graficos guardados: grafico_tecnico.png y grafico_ejecutivo.png")
