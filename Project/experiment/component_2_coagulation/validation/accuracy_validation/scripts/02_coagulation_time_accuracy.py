# step 2 - scores the deployed coagulation-time model (Model 2), isolated and chained after Model 1 like the real app
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

c.title("STEP 2 - COAGULATION TIME MODEL (MODEL 2) ACCURACY ON THE HELD-OUT TEST SPLIT")
_, out_dir, fig_dir = c.folders(__file__)

models = c.load_deployed_models()
meta = models.metadata
test = c.read_test_split()
print(f"  model version: {meta.coagulation_time_version} | test batches: {len(test)}")

# (a) isolated: same recipe as the model card - actual water/acid as inputs
x_isolated = test.rename(columns={"latex_temperature_C": "latex_temperature_C"})[list(meta.coagulation_time_features)]
test["pred_time_isolated_min"] = np.asarray(models.coagulation_time.predict(x_isolated)).reshape(-1)

# (b) end-to-end: water/acid come from Model 1's own prediction, as the app does it
wa = np.asarray(models.water_acid.predict(test[list(meta.water_acid_features)]))
chained = test[list(meta.coagulation_time_features)].copy()
chained["water_amount_L"] = wa[:, 0]
chained["prepared_1pct_formic_acid_solution_mL"] = wa[:, 1]
test["pred_time_end_to_end_min"] = np.asarray(models.coagulation_time.predict(chained)).reshape(-1)

card = json.loads(
    (c.PROJECT_DIR / "backend" / "app" / "ml" / "component_2_coagulation"
     / "component2_model_metadata.json").read_text(encoding="utf-8")
)["coagulation_time"]["test_metrics"]["coagulation_time_minutes"]

rows = []
for label, pred_col in (("isolated", "pred_time_isolated_min"), ("end_to_end", "pred_time_end_to_end_min")):
    m = c.regression_metrics(test["coagulation_time_minutes"], test[pred_col])
    rows.append(c.check(f"time_{label}_R2", m["R2"], f">= {c.CRITERIA['time_r2']}", m["R2"] >= c.CRITERIA["time_r2"]))
    rows.append(c.check(f"time_{label}_MAE", m["MAE"], f"<= {c.CRITERIA['time_mae_min']} min",
                         m["MAE"] <= c.CRITERIA["time_mae_min"]))

rows.append(c.check(
    "time_isolated_matches_model_card_MAE", c.regression_metrics(test["coagulation_time_minutes"], test["pred_time_isolated_min"])["MAE"],
    f"within {c.CRITERIA['metric_tolerance']:.0%} of {card['MAE']}",
    c.within_tolerance(c.regression_metrics(test["coagulation_time_minutes"], test["pred_time_isolated_min"])["MAE"],
                        card["MAE"], c.CRITERIA["metric_tolerance"]),
    note=f"card={card['MAE']}"))

end_to_end_extra_mae = (
    c.regression_metrics(test["coagulation_time_minutes"], test["pred_time_end_to_end_min"])["MAE"]
    - c.regression_metrics(test["coagulation_time_minutes"], test["pred_time_isolated_min"])["MAE"]
)
rows.append(c.check(
    "end_to_end_extra_MAE_from_chaining", end_to_end_extra_mae, "<= 5 min",
    end_to_end_extra_mae <= 5.0,
    note="extra minutes of error from using Model 1's predicted water/acid instead of the farmer's actual amounts"))

fig, ax = c.new_figure("Model 2 - predicted vs actual coagulation time (end-to-end app pipeline)",
                        "actual minutes", "predicted minutes")
lo, hi = test["coagulation_time_minutes"].min(), test["coagulation_time_minutes"].max()
ax.plot([lo, hi], [lo, hi], color=c.MUTED, linewidth=1, linestyle="--")
ax.scatter(test["coagulation_time_minutes"], test["pred_time_end_to_end_min"], s=14, color=c.ORANGE, alpha=0.6, edgecolors="none")
c.save_figure(fig, fig_dir / "02_coagulation_time_predicted_vs_actual.png")

fig, ax = c.new_figure("Error added by chaining Model 1 into Model 2", "isolated error (min)", "end-to-end error (min)")
iso_err = (test["pred_time_isolated_min"] - test["coagulation_time_minutes"]).abs()
e2e_err = (test["pred_time_end_to_end_min"] - test["coagulation_time_minutes"]).abs()
lo, hi = 0, max(iso_err.max(), e2e_err.max())
ax.plot([lo, hi], [lo, hi], color=c.MUTED, linewidth=1, linestyle="--")
ax.scatter(iso_err, e2e_err, s=14, color=c.AQUA, alpha=0.6, edgecolors="none")
c.save_figure(fig, fig_dir / "02_chaining_error_comparison.png")

c.save(pd.DataFrame(rows), out_dir / "02_coagulation_time_checks.csv")
c.save(test[["batch_id", "coagulation_time_minutes", "pred_time_isolated_min", "pred_time_end_to_end_min"]],
       out_dir / "02_coagulation_time_predictions.csv")
