"""
Scenario validation 1 - do the what-if states exist in the past data?
A shifted state is supported when ANOTHER past batch has the same layer, an
elapsed time within 6 h, temperature within 0.75 deg C and humidity within 3 points.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("SCENARIO 1 - HISTORICAL SUPPORT")
base = c.read_input(INPUTS / "scenario_base_rows.csv")
hist = c.read_input(INPUTS / "historical_hourly_states.csv")
rows = []
for name, (dt, dh) in {"no change": (0.0, 0.0), **c.SCENARIOS}.items():
    hits = 0
    for layer, b in base.groupby("Layer_ID"):
        h = hist[hist["Layer_ID"] == layer]
        near = ((np.abs(b["Elapsed_Drying_Hours"].to_numpy()[:, None] - h["Elapsed_Drying_Hours"].to_numpy()) <= 6)
                & (np.abs(b["Temperature_C"].to_numpy()[:, None] + dt - h["Temperature_C"].to_numpy()) <= 0.75)
                & (np.abs(b["Humidity_%"].to_numpy()[:, None] + dh - h["Humidity"].to_numpy()) <= 3)
                & (b["Batch_ID"].to_numpy()[:, None] != h["Batch_ID"].to_numpy()))
        hits += int(near.any(axis=1).sum())
    rows.append({"Scenario": name, "States": len(base), "Supported": hits, "Support_Share": hits / len(base)})
s = pd.DataFrame(rows)
print(s.round(3).to_string(index=False))
c.save(s, OUTPUTS / "01_scenario_support.csv")
need, tested = c.CRITERIA["scenario_support"], s[s["Scenario"] != "no change"]
c.save(pd.DataFrame([c.check(f"Historical support, scenario {r.Scenario}", r.Support_Share, f">= {need}", r.Support_Share >= need)
                     for r in tested.itertuples()]), OUTPUTS / "01_support_checks.csv")
fig, ax = c.new_figure("What-if states that also occurred in another past batch", "Scenario (T in °C, H in humidity points)", "States supported (%)", (9, 4.5))
ax.bar_label(ax.bar(s["Scenario"], s["Support_Share"] * 100, 0.6, color=c.BLUE), fmt="%.0f%%", color=c.INK, padding=3)
ax.axhline(need * 100, color=c.INK, linewidth=1, linestyle="--")
ax.set_ylim(0, 110)
c.save_figure(fig, FIGURES / "01_scenario_support.png")
