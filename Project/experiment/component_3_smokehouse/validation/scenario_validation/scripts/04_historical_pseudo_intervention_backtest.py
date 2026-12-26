"""
Scenario validation 4 - natural hour-to-hour temperature moves as pseudo-interventions.
When the mean temperature of a layer moved >= 1 deg C and its actual risk level
changed, did the predicted risk move the same way? The remaining drying time is
not used here: within one layer it always falls exactly 1 h per hour.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("SCENARIO 4 - PSEUDO-INTERVENTION BACKTEST (FIRE RISK)")
h = c.read_input(INPUTS / "historical_hourly_states.csv").sort_values([*c.SEQ, "Assessment"])
h["Level"] = h["Fire_Risk_Label"].map(c.LABELS.index)
g = h.groupby(c.SEQ)
h["dT"], h["dLevel"], h["dP"] = g["Temperature_C"].diff(), g["Level"].diff(), g["P_Alert"].diff()
h = h[g["Assessment"].diff() == pd.Timedelta(hours=1)]
events = h[h["dT"].abs() >= 1].copy()
events["Direction"] = np.where(events["dT"] > 0, "Warmer", "Cooler")
changed = events[events["dLevel"] != 0].copy()
changed["Agree"] = np.sign(changed["dP"]) == np.sign(changed["dLevel"])
c.save(changed[[*c.SEQ, "Assessment", "Direction", "dT", "dLevel", "dP", "Agree"]], OUTPUTS / "04_pseudo_intervention_events.csv")
s = events.groupby("Direction").agg(Events=("dT", "size"), Actual_Risk_Up=("dLevel", lambda v: (v > 0).mean()), Actual_Risk_Down=("dLevel", lambda v: (v < 0).mean()),
                                    Mean_Predicted_Risk_Change=("dP", "mean")).reset_index()
print(s.round(3).to_string(index=False))
c.save(s, OUTPUTS / "04_pseudo_intervention_summary.csv")
need, value = c.CRITERIA["direction_agreement"], changed["Agree"].mean()
c.save(pd.DataFrame([c.check("Risk change direction after natural temperature moves", value, f">= {need}", value >= need,
                             f"{len(changed)} changes in {len(events)} events, {changed['Batch_ID'].nunique()} batches")]), OUTPUTS / "04_pseudo_intervention_checks.csv")
fig, ax = c.new_figure("Mean predicted risk change after a natural temperature move of 1 °C or more", "", "Change in elevated-risk probability")
ax.bar_label(ax.bar(s["Direction"], s["Mean_Predicted_Risk_Change"], 0.45, color=c.BLUE), fmt="%.3f", color=c.INK, padding=3)
ax.axhline(0, color=c.INK, linewidth=1)
ax.margins(y=0.15)
c.save_figure(fig, FIGURES / "04_pseudo_intervention.png")
