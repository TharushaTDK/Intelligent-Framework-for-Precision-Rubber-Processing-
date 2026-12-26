"""
Scenario validation 2 - do model responses point the same way as past data?
Historical direction: Spearman association inside each layer and 12 h elapsed
band, so drying progress itself is not mistaken for a temperature effect.
This is association, not proof of cause.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("SCENARIO 2 - RESPONSE CONSISTENCY WITH HISTORY")
hist = c.read_input(INPUTS / "historical_hourly_states.csv")
base = c.read_input(INPUTS / "scenario_base_rows.csv")
scen = c.read_input(INPUTS / "scenario_predictions.csv").merge(base[["Base_ID", "Layer_ID", "Elapsed_Drying_Hours"]], on="Base_ID")
for frame in (hist, scen):
    frame["Band_h"] = (frame["Elapsed_Drying_Hours"] // 12 * 12).astype(int)
hist["Elevated"] = (hist["Fire_Risk_Label"] != "Normal").astype(int)
rows = []
for (layer, band), g in hist.groupby(["Layer_ID", "Band_h"]):
    if g["Batch_ID"].nunique() < 6:
        continue
    for factor, column, scenario in (("Temperature", "Temperature_C", "T+2"), ("Humidity", "Humidity", "H+5")):
        m = scen[(scen["Layer_ID"] == layer) & (scen["Band_h"] == band) & (scen["Scenario"] == scenario)]
        for outcome, actual, effect in (("Remaining time", "Remaining_Drying_Time", "Effect_Hours"), ("Fire risk", "Elevated", "Effect_Risk")):
            # Drying time: compare total drying time, so hours inside a band do not matter.
            target = "Total_Drying_Hours" if outcome == "Remaining time" else actual
            rows.append({"Layer_ID": layer, "Band_h": band, "Factor": factor, "Outcome": outcome,
                         "Historical_Association": c.spearman(g[column], g[target]), "Mean_Model_Effect": m[effect].mean()})
r = pd.DataFrame(rows).dropna()
r["Agree"] = np.sign(r["Historical_Association"]) == np.sign(r["Mean_Model_Effect"])
c.save(r, OUTPUTS / "02_response_consistency_by_band.csv")
need, checks = c.CRITERIA["direction_agreement"], []
for (factor, outcome), g in r.groupby(["Factor", "Outcome"]):
    checks.append(c.check(f"{outcome}: {factor.lower()} response direction", g["Agree"].mean(), f">= {need}", g["Agree"].mean() >= need, f"{len(g)} layer/time bands"))
c.save(pd.DataFrame(checks), OUTPUTS / "02_response_checks.csv")
fig, ax = c.new_figure("Model response direction agrees with past data", "", "Layer/time bands in agreement (%)", (8.5, 4.5))
shares = r.groupby(["Outcome", "Factor"])["Agree"].mean() * 100
ax.bar_label(ax.bar([f"{o}\n{f}" for o, f in shares.index], shares, 0.5, color=c.BLUE), fmt="%.0f%%", color=c.INK, padding=3)
ax.axhline(50, color=c.INK, linewidth=1, linestyle="--")
ax.set_ylim(0, 110)
c.save_figure(fig, FIGURES / "02_response_consistency.png")
