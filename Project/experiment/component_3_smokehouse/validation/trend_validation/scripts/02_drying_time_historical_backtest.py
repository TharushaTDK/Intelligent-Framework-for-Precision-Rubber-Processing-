"""
Trend validation 2 - predicted against actual remaining drying time.
Leave-one-batch-out predictions, compared with a naive clock (mean total time of
the other batches minus elapsed time). Beating the clock matters more than R2,
because remaining time falls with elapsed time in every batch.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("TREND 2 - DRYING-TIME BACKTEST")
d = c.read_input(INPUTS / "historical_drying_predictions.csv")


def scores(g, column="Pred_Remaining"):
    e = g[column] - g["Remaining_Drying_Time"]
    total = ((g["Remaining_Drying_Time"] - g["Remaining_Drying_Time"].mean()) ** 2).sum()
    return {"Rows": len(g), "MAE_h": e.abs().mean(), "RMSE_h": np.sqrt((e ** 2).mean()),
            "Bias_h": e.mean(), "R2": 1 - (e ** 2).sum() / total}


held = d[d["Deployed_Remaining"].notna()]
overall = pd.DataFrame([
    {"Predictor": "Refitted model, all 12 batches", **scores(d)},
    {"Predictor": "Naive clock, all 12 batches", **scores(d, "Naive_Remaining")},
    {"Predictor": "Deployed model, 2 held-out batches", **scores(held, "Deployed_Remaining")},
    {"Predictor": "Naive clock, 2 held-out batches", **scores(held, "Naive_Remaining")},
])
print(overall.round(3).to_string(index=False))
c.save(overall, OUTPUTS / "02_drying_time_overall.csv")
by_batch = pd.DataFrame([{"Batch_ID": b, **scores(g), "Naive_MAE_h": scores(g, "Naive_Remaining")["MAE_h"]}
                         for b, g in d.groupby("Batch_ID")])
c.save(by_batch, OUTPUTS / "02_drying_time_by_batch.csv")
c.save(pd.DataFrame([{"Layer_ID": b, **scores(g)} for b, g in d.groupby("Layer_ID")]), OUTPUTS / "02_drying_time_by_layer.csv")
phase = pd.cut(d["Elapsed_Drying_Hours"], [-1, 24, 48, 72, 96, 200], labels=["0-24 h", "24-48 h", "48-72 h", "72-96 h", "96+ h"])
c.save(pd.DataFrame([{"Phase": b, **scores(g), "Naive_MAE_h": scores(g, "Naive_Remaining")["MAE_h"]}
                     for b, g in d.groupby(phase, observed=True)]), OUTPUTS / "02_drying_time_by_phase.csv")
model, naive, dep = overall.iloc[0], overall.iloc[1], overall.iloc[2]
# Batch-level interval from per-batch sums (fast and exact for MAE).
low, high = c.batch_bootstrap(by_batch, lambda b: np.average(b["MAE_h"], weights=b["Rows"]))
better = int((by_batch["MAE_h"] < by_batch["Naive_MAE_h"]).sum())
c.save(pd.DataFrame([
    c.check("Drying-time R2, leave-one-batch-out", model.R2, f">= {c.CRITERIA['r2']}", model.R2 >= c.CRITERIA["r2"]),
    c.check("Drying-time MAE in hours, leave-one-batch-out", model.MAE_h, f"< naive clock {naive.MAE_h:.2f}",
            model.MAE_h < naive.MAE_h, f"95% batch interval {low:.2f}-{high:.2f} h; better than clock in {better}/12 batches"),
    c.check("Drying-time MAE in hours, deployed model on held-out batches", dep.MAE_h,
            f"< naive clock {overall.iloc[3].MAE_h:.2f}", dep.MAE_h < overall.iloc[3].MAE_h, "2 batches only"),
]), OUTPUTS / "02_drying_time_checks.csv")
fig, ax = c.new_figure("Predicted and actual remaining drying time (unseen batches)", "Actual remaining time (h)", "Predicted remaining time (h)", (6.5, 6))
ax.scatter(d["Remaining_Drying_Time"], d["Pred_Remaining"], s=3, alpha=0.2, color=c.BLUE, linewidths=0, rasterized=True)
top = d["Remaining_Drying_Time"].max()
ax.plot([0, top], [0, top], color=c.INK, linewidth=1.2)
ax.annotate("perfect prediction", (top * 0.72, top * 0.72), (top * 0.74, top * 0.6), color=c.MUTED)
c.save_figure(fig, FIGURES / "02_predicted_vs_actual.png")
fig, ax = c.new_figure("Drying-time error by past batch", "Batch", "Mean absolute error (h)", (10, 4.8))
x = np.arange(len(by_batch))
ax.bar(x - 0.2, by_batch["MAE_h"], 0.37, color=c.BLUE, label="Model")
ax.bar(x + 0.2, by_batch["Naive_MAE_h"], 0.37, color=c.ORANGE, label="Naive clock")
ax.set_xticks(x, by_batch["Batch_ID"], rotation=35, ha="right")
ax.legend(frameon=False)
c.save_figure(fig, FIGURES / "02_error_by_batch.png")
