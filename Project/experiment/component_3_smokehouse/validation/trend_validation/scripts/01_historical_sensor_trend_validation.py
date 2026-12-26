"""
Trend validation 1 - do the past sensor readings show the expected drying trend?
Humidity should fall and the first-day temperature should rise in each layer.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("TREND 1 - HISTORICAL SENSOR TRENDS")
d = c.read_input(INPUTS / "historical_drying_predictions.csv")
rows = []
for (batch, layer), g in d.groupby(c.SEQ):
    first_day = g[g["Elapsed_Drying_Hours"] <= 24]
    rows.append({"Batch_ID": batch, "Layer_ID": layer,
                 "Humidity_Spearman_Full": c.spearman(g["Elapsed_Drying_Hours"], g["Humidity_%"]),
                 "Temperature_Spearman_First24h": c.spearman(first_day["Elapsed_Drying_Hours"], first_day["Temperature_C"])})
s = pd.DataFrame(rows)
c.save(s, OUTPUTS / "01_sensor_trend_by_sequence.csv")
need = c.CRITERIA["sensor_trend_share"]
hum, temp = (s["Humidity_Spearman_Full"] < 0).mean(), (s["Temperature_Spearman_First24h"] > 0).mean()
c.save(pd.DataFrame([
    c.check("Layer sequences with falling humidity", hum, f">= {need}", hum >= need, f"{len(s)} sequences"),
    c.check("Layer sequences with rising temperature in first 24 h", temp, f">= {need}", temp >= need, f"{len(s)} sequences"),
]), OUTPUTS / "01_sensor_trend_checks.csv")
profile = d.assign(Hour=d["Elapsed_Drying_Hours"] // 6 * 6).groupby("Hour")[["Temperature_C", "Humidity_%"]].mean()
for column, color, name, unit in (("Humidity_%", c.BLUE, "humidity", "Relative humidity (%)"),
                                  ("Temperature_C", c.ORANGE, "temperature", "Temperature (°C)")):
    fig, ax = c.new_figure(f"Mean {name} during drying, 12 past batches", "Elapsed drying time (h)", unit)
    ax.plot(profile.index, profile[column], color=color, linewidth=2)
    c.save_figure(fig, FIGURES / f"01_{name}_trend.png")
