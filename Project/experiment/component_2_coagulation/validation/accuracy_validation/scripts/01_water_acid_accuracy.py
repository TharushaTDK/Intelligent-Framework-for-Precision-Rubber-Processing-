# step 1 - scores the deployed water/acid model (Model 1) on the held-out test split, no refitting
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

c.title("STEP 1 - WATER / ACID MODEL (MODEL 1) ACCURACY ON THE HELD-OUT TEST SPLIT")
_, out_dir, fig_dir = c.folders(__file__)

models = c.load_deployed_models()
meta = models.metadata
test = c.read_test_split()
print(f"  model version: {meta.water_acid_version} | test batches: {len(test)}")

X = test[list(meta.water_acid_features)]
pred = np.asarray(models.water_acid.predict(X))
test["pred_water_amount_L"] = pred[:, 0]
test["pred_prepared_1pct_formic_acid_solution_mL"] = pred[:, 1]

card = json.loads(
    (c.PROJECT_DIR / "backend" / "app" / "ml" / "component_2_coagulation"
     / "component2_model_metadata.json").read_text(encoding="utf-8"))["water_acid"]["test_metrics"]

rows = []
for target, pred_col, card_key in (
    ("water_amount_L", "pred_water_amount_L", "water_amount_L"),
    ("prepared_1pct_formic_acid_solution_mL", "pred_prepared_1pct_formic_acid_solution_mL",
     "prepared_1pct_formic_acid_solution_mL"),
):
    m = c.regression_metrics(test[target], test[pred_col])
    unit = "L" if target == "water_amount_L" else "mL"
    r2_name = "water_r2" if target == "water_amount_L" else "acid_r2"
    mae_name = "water_mae_L" if target == "water_amount_L" else "acid_mae_mL"
    rows.append(c.check(f"{target}_R2", m["R2"], f">= {c.CRITERIA[r2_name]}", m["R2"] >= c.CRITERIA[r2_name]))
    rows.append(c.check(f"{target}_MAE", m["MAE"], f"<= {c.CRITERIA[mae_name]} {unit}",
                         m["MAE"] <= c.CRITERIA[mae_name]))
    ref = card[card_key]
    rows.append(c.check(
        f"{target}_matches_model_card_MAE", m["MAE"], f"within {c.CRITERIA['metric_tolerance']:.0%} of {ref['MAE']}",
        c.within_tolerance(m["MAE"], ref["MAE"], c.CRITERIA["metric_tolerance"]),
        note=f"reproduced={m['MAE']:.4f}, card={ref['MAE']}"))
    rows.append(c.check(
        f"{target}_matches_model_card_R2", m["R2"], f"within {c.CRITERIA['metric_tolerance']:.0%} of {ref['R2']}",
        c.within_tolerance(m["R2"], ref["R2"], c.CRITERIA["metric_tolerance"]),
        note=f"reproduced={m['R2']:.4f}, card={ref['R2']}"))

    fig, ax = c.new_figure(f"Model 1 - predicted vs actual {target}", f"actual {unit}", f"predicted {unit}")
    lo, hi = test[target].min(), test[target].max()
    ax.plot([lo, hi], [lo, hi], color=c.MUTED, linewidth=1, linestyle="--")
    ax.scatter(test[target], test[pred_col], s=14, color=c.BLUE, alpha=0.6, edgecolors="none")
    c.save_figure(fig, fig_dir / f"01_{target}_predicted_vs_actual.png")

c.save(pd.DataFrame(rows), out_dir / "01_water_acid_checks.csv")
c.save(test[["batch_id", "drc", "latex_volume_L", "water_amount_L", "pred_water_amount_L",
             "prepared_1pct_formic_acid_solution_mL", "pred_prepared_1pct_formic_acid_solution_mL"]],
       out_dir / "01_water_acid_predictions.csv")
