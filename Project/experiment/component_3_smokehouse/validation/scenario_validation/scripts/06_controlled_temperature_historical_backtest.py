"""
Scenario validation 6 - temperature effect after controlling for other factors.
Linear regression of drying time on temperature with humidity, elapsed time,
layer and smokehouse held constant, fitted once to actual and once to predicted
values. Repeated without each batch to see whether the sign depends on one batch.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("SCENARIO 6 - CONTROLLED TEMPERATURE BACKTEST")
h = c.read_input(INPUTS / "historical_hourly_states.csv")
scen = c.read_input(INPUTS / "scenario_predictions.csv")


def coefficients(g, target):
    t = g["Elapsed_Drying_Hours"] / 24
    X = np.column_stack([np.ones(len(g)), g["Temperature_C"], g["Humidity"], t, t ** 2, t ** 3, g["Layer_ID"] == "L2",
                         g["Layer_ID"] == "L3", g["Smokehouse_ID"] == "SH02"]).astype(float)
    return np.linalg.lstsq(X, g[target].to_numpy(float), rcond=None)[0][1]


rows = []
for left_out in ["none", *sorted(h["Batch_ID"].unique())]:
    g = h[h["Batch_ID"] != left_out]
    rows.append({"Batch_Left_Out": left_out, "Actual_h_per_C": coefficients(g, "Remaining_Drying_Time"),
                 "Predicted_h_per_C": coefficients(g, "Pred_Remaining")})
r = pd.DataFrame(rows)
print(r.round(3).to_string(index=False))
c.save(r, OUTPUTS / "06_controlled_temperature_effect.csv")
full, loo = r.iloc[0], r.iloc[1:]
stable = (np.sign(loo["Actual_h_per_C"]) == np.sign(full["Actual_h_per_C"])).mean()
same = (np.sign(loo["Actual_h_per_C"]) == np.sign(loo["Predicted_h_per_C"])).mean()
what_if = scen.loc[scen["Scenario"] == "T+1", "Effect_Hours"].mean()
agree = float(np.sign(what_if) == np.sign(full["Actual_h_per_C"]))
need = c.CRITERIA["robust_sign"]
c.save(pd.DataFrame([
    c.check("Historical temperature effect keeps its sign without any one batch", stable, f">= {need}", stable >= need, f"{full['Actual_h_per_C']:.2f} h per °C"),
    c.check("Actual and predicted controlled effect have the same sign", same, f">= {need}", same >= need, f"predicted {full['Predicted_h_per_C']:.2f} h per °C"),
    c.check("Model what-if (+1 °C) has the sign of the historical effect (1 = yes)", agree, "= 1", agree == 1, f"what-if {what_if:.2f} h per °C"),
]), OUTPUTS / "06_controlled_checks.csv")
fig, ax = c.new_figure("Controlled temperature effect, leaving out one batch at a time", "Batch left out", "Hours of drying time per °C", (10, 4.8))
x = np.arange(len(r))
ax.bar(x - 0.2, r["Actual_h_per_C"], 0.37, color=c.ORANGE, label="Actual history")
ax.bar(x + 0.2, r["Predicted_h_per_C"], 0.37, color=c.BLUE, label="Model predictions")
ax.axhline(0, color=c.INK, linewidth=1)
ax.set_xticks(x, r["Batch_Left_Out"], rotation=35, ha="right")
ax.margins(y=0.2)
ax.legend(frameon=False, loc="upper left", ncols=2)
c.save_figure(fig, FIGURES / "06_controlled_temperature.png")
