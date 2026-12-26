"""
Trend validation 3 - does the predicted remaining time fall over time, and as
fast as the real one? Actual remaining time always falls 1 h per hour, so this
checks the stability of the prediction curve, not its accuracy.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("TREND 3 - DIRECTION AND SPEED OF THE PREDICTED TREND")
d = c.read_input(INPUTS / "historical_drying_predictions.csv")
rows, slopes = [], []
for (batch, layer), g in d.groupby(c.SEQ):
    s = g.set_index("Timestamp")["Pred_Remaining"]
    for hours in (1, 3, 6, 12):
        change = (s - s.shift(freq=f"{hours}h").reindex(s.index)).dropna()  # exact timestamps only
        rows.append({"Batch_ID": batch, "Layer_ID": layer, "Window_h": hours, "Windows": len(change), "Falling": int((change < 0).sum())})
    slopes.append({"Batch_ID": batch, "Layer_ID": layer,
                   "Predicted_Slope": np.polyfit(g["Elapsed_Drying_Hours"], g["Pred_Remaining"], 1)[0],
                   "Actual_Slope": np.polyfit(g["Elapsed_Drying_Hours"], g["Remaining_Drying_Time"], 1)[0]})
w, s = pd.DataFrame(rows), pd.DataFrame(slopes)
c.save(w, OUTPUTS / "03_direction_by_sequence.csv")
c.save(s, OUTPUTS / "03_slopes_by_sequence.csv")
total = w.groupby("Window_h")[["Windows", "Falling"]].sum()
total["Share_Falling"] = total["Falling"] / total["Windows"]
print(total.round(3).to_string())
c.save(total.reset_index(), OUTPUTS / "03_direction_by_window.csv")
share, ratio, tol = total.loc[6, "Share_Falling"], s["Predicted_Slope"] / s["Actual_Slope"], c.CRITERIA["slope_tolerance"]
need = c.CRITERIA["trend_direction_6h"]
c.save(pd.DataFrame([
    c.check("6 h windows with falling predicted time", share, f">= {need}", share >= need),
    c.check("Median predicted/actual slope ratio", ratio.median(), f"within 1 +/- {tol}", abs(ratio.median() - 1) <= tol,
            f"{int((abs(ratio - 1) <= tol).sum())}/{len(s)} sequences within tolerance"),
]), OUTPUTS / "03_direction_checks.csv")
fig, ax = c.new_figure("How often the predicted remaining time falls", "Time window (h)", "Share of windows (%)")
bars = ax.bar([str(i) for i in total.index], total["Share_Falling"] * 100, 0.5, color=c.BLUE)
ax.bar_label(bars, fmt="%.0f%%", color=c.INK, padding=3)
ax.set_ylim(0, 110)
c.save_figure(fig, FIGURES / "03_trend_direction.png")
