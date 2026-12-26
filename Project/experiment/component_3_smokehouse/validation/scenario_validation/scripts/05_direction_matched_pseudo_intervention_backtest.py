"""
Scenario validation 5 - matched pairs of past batches.
Same smokehouse, layer and elapsed hour, humidity within 5 points, but one batch
>= 1 deg C warmer. Did the warmer batch really finish earlier or later, and did
the model say the same? Hours are averaged per batch pair so that long pairs do
not dominate.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("SCENARIO 5 - DIRECTION-MATCHED BATCH PAIRS (DRYING TIME)")
h = c.read_input(INPUTS / "historical_hourly_states.csv")
h["Hour"] = h["Elapsed_Drying_Hours"].round().astype(int)
h = h.drop_duplicates([*c.SEQ, "Hour"])
m = h.merge(h, on=["Smokehouse_ID", "Layer_ID", "Hour"], suffixes=("_warm", "_cool"))
m = m[(m["Batch_ID_warm"] != m["Batch_ID_cool"]) & (m["Temperature_C_warm"] - m["Temperature_C_cool"] >= 1)
      & ((m["Humidity_warm"] - m["Humidity_cool"]).abs() <= 5)].copy()
m["Actual_Diff_h"] = m["Total_Drying_Hours_warm"] - m["Total_Drying_Hours_cool"]
m["Pred_Diff_h"] = m["Pred_Remaining_warm"] - m["Pred_Remaining_cool"]
pairs = m.groupby(["Smokehouse_ID", "Layer_ID", "Batch_ID_warm", "Batch_ID_cool"]).agg(
    Matched_Hours=("Hour", "size"), Actual_Diff_h=("Actual_Diff_h", "mean"), Pred_Diff_h=("Pred_Diff_h", "mean")).reset_index()
pairs = pairs[(pairs["Matched_Hours"] >= 3) & (pairs["Actual_Diff_h"].abs() >= 1)].copy()
pairs["Agree"] = np.sign(pairs["Actual_Diff_h"]) == np.sign(pairs["Pred_Diff_h"])
c.save(pairs, OUTPUTS / "05_matched_pairs.csv")
need, value, faster = c.CRITERIA["direction_agreement"], pairs["Agree"].mean(), (pairs["Actual_Diff_h"] < 0).mean()
c.save(pd.DataFrame([c.check("Drying-time direction in matched batch pairs", value, f">= {need}", value >= need,
                             f"{len(pairs)} pairs (not independent); warmer batch really finished earlier in {faster:.0%}")]), OUTPUTS / "05_matched_checks.csv")
fig, ax = c.new_figure("Warmer minus cooler batch at the same drying hour", "Actual difference in drying time (h)", "Predicted difference (h)", (6.5, 6))
ax.scatter(pairs["Actual_Diff_h"], pairs["Pred_Diff_h"], s=36, color=c.BLUE, edgecolors=c.SURFACE, linewidths=1)
ax.axhline(0, color=c.INK, linewidth=1)
ax.axvline(0, color=c.INK, linewidth=1)
c.save_figure(fig, FIGURES / "05_matched_pairs.png")
