"""
Priority validation 3 - is the right layer put first?
(a) Fire risk: hours in which the layers of a batch had different actual levels.
(b) Drying: pairs of layers that finished at different times.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("PRIORITY 3 - WHICH LAYER FIRST?")
d = c.read_input(INPUTS / "historical_risk_predictions.csv")
a = d.groupby(["Batch_ID", "Assessment", "Layer_ID"], as_index=False).agg(
    P_Alert=("P_Alert", "mean"), Temperature_C=("Temperature_C", "mean"), Label=("Fire_Risk_Label", "first"),
    Remaining=("Remaining_Drying_Time", "first"), Pred=("Pred_Remaining", "first"))
a["Level"] = a["Label"].map(c.LABELS.index)
risk, pairs = [], []
for (batch, hour), g in a.groupby(["Batch_ID", "Assessment"]):
    if len(g) > 1 and g["Level"].nunique() > 1:
        best = g["Level"].max()
        risk.append({"Batch_ID": batch, "Assessment": hour, "Model_Correct": g.loc[g["P_Alert"].idxmax(), "Level"] == best,
                     "Hottest_Layer_Correct": g.loc[g["Temperature_C"].idxmax(), "Level"] == best,
                     "Random_Chance": (g["Level"] == best).mean()})
    r = g.to_dict("records")
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            gap = r[i]["Remaining"] - r[j]["Remaining"]
            if abs(gap) >= 1:  # layers finishing less than 1 h apart have no meaningful order
                pairs.append({"Batch_ID": batch, "Assessment": hour, "Layers": f"{r[i]['Layer_ID']}-{r[j]['Layer_ID']}",
                              "Actual_Gap_h": gap, "Predicted_Gap_h": r[i]["Pred"] - r[j]["Pred"]})
risk, pairs = pd.DataFrame(risk), pd.DataFrame(pairs)
pairs["Agree"] = np.where(pairs["Predicted_Gap_h"] == 0, 0.5, np.sign(pairs["Predicted_Gap_h"]) == np.sign(pairs["Actual_Gap_h"])).astype(float)
c.save(risk, OUTPUTS / "03_risk_layer_priority.csv")
order = pairs.groupby(["Batch_ID", "Layers"]).agg(Hours=("Agree", "size"), Agreement=("Agree", "mean"), Mean_Actual_Gap_h=("Actual_Gap_h", "mean"),
                                                  Mean_Predicted_Gap_h=("Predicted_Gap_h", "mean")).reset_index()
c.save(order, OUTPUTS / "03_drying_order_by_layer_pair.csv")
# Simple comparator: always assume the lower layer (L1 < L2 < L3) dries first.
pairs["Fixed_Rule"] = (pairs["Actual_Gap_h"] < 0).astype(float)
fixed = pairs.groupby(["Batch_ID", "Layers"])["Fixed_Rule"].mean().mean()
model, hottest, chance = risk["Model_Correct"].mean(), risk["Hottest_Layer_Correct"].mean(), risk["Random_Chance"].mean()
agree, need = order["Agreement"].mean(), c.CRITERIA["pairwise_agreement"]
c.save(pd.DataFrame([
    c.check("Riskiest layer ranked first", model, f"> hottest-layer rule {hottest:.3f}", model > hottest,
            f"{len(risk)} hours, {risk['Batch_ID'].nunique()} batches; random = {chance:.3f}"),
    c.check("Slower-drying layer identified (mean of layer pairs)", agree, f">= {need}", agree >= need, f"{len(order)} layer pairs; chance = 0.5; always 'lower layer first' = {fixed:.3f}"),
]), OUTPUTS / "03_layer_priority_checks.csv")
fig, ax = c.new_figure("Riskiest layer ranked first", "", "Hours correct (%)")
ax.bar_label(ax.bar(["Model", "Hottest layer", "Random"], [model * 100, hottest * 100, chance * 100], 0.5, color=[c.BLUE, c.ORANGE, "#bdbdbd"]),
             fmt="%.0f%%", color=c.INK, padding=3)
ax.set_ylim(0, 110)
c.save_figure(fig, FIGURES / "03_layer_priority.png")
