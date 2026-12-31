# step 2 - checks the density what-if slider against the real inference function and historical direction
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

c.title("STEP 2 - DENSITY WHAT-IF SENSITIVITY, AGAINST HISTORICAL RELATIONSHIPS")
_, out_dir, fig_dir = c.folders(__file__)

service = c.load_service()
models = c.load_deployed_models()
history = c.read_history()
test = c.read_test_split().sample(n=30, random_state=c.SEED).reset_index(drop=True)

low, high = models.metadata.training_ranges["diluted_latex_density_g_cm3"]
DENSITY_GRID = np.round(np.linspace(low, high, 15), 6)

# the raw pairwise correlation is weak since density's effect is confounded with drc/volume/temperature -
# the partial correlation (controlling for those) isolates density's own relationship with time, matching
# the project's own ablation study (34_density_meter_contribution.py) that density meaningfully helps Model 2
raw_corr = history[["diluted_latex_density_g_cm3", "coagulation_time_minutes"]].corr().iloc[0, 1]
hist_corr = c.partial_correlation(
    history["diluted_latex_density_g_cm3"], history["coagulation_time_minutes"],
    history[["drc", "latex_volume_L", "latex_temperature_C"]])
hist_sign = np.sign(hist_corr)
print(f"  historical correlation density-time: raw={raw_corr:.3f}, partial (controlling for drc/volume/"
      f"temperature)={hist_corr:.3f} (sign {hist_sign:+.0f}) over density range {low}-{high}")

sweeps = []
for i, base in test.iterrows():
    for density in DENSITY_GRID:
        result = service.run_coagulation_inference(
            drc=float(base["drc"]), latex_volume_L=float(base["latex_volume_L"]), include_time=True,
            density=float(density), temperature=float(base["latex_temperature_C"]),
        )
        sweeps.append({
            "base_batch": base["batch_id"], "density_g_cm3": density,
            "coagulation_time_min": result.coagulation_time_hours * 60,
        })

sweeps = pd.DataFrame(sweeps)
c.save(sweeps, out_dir / "02_density_sweep_detail.csv")

per_batch = []
for batch_id, group in sweeps.groupby("base_batch"):
    group = group.sort_values("density_g_cm3")
    slope_sign = np.sign(np.polyfit(group["density_g_cm3"], group["coagulation_time_min"], 1)[0])
    rel_jump = group["coagulation_time_min"].diff().abs().max() / group["coagulation_time_min"].mean()
    per_batch.append({
        "base_batch": batch_id, "model_slope_sign": slope_sign,
        "matches_historical_sign": slope_sign == hist_sign,
        "max_relative_step_jump": rel_jump,
    })
per_batch = pd.DataFrame(per_batch)
c.save(per_batch, out_dir / "02_density_per_batch_direction.csv")

smooth_ok = (per_batch["max_relative_step_jump"] <= 0.25).mean()
rows = [
    c.check("density_direction_matches_history", per_batch["matches_historical_sign"].mean(),
            f">= {c.CRITERIA['direction_agreement']}",
            per_batch["matches_historical_sign"].mean() >= c.CRITERIA["direction_agreement"],
            note=f"{int(per_batch['matches_historical_sign'].sum())} of {len(per_batch)} base batches, "
                 f"historical partial correlation {hist_corr:.3f} (raw correlation {raw_corr:.3f})"),
    c.check("density_response_is_smooth", smooth_ok, ">= 0.80", smooth_ok >= 0.80,
            note="share of base batches where no single 0.0005 density step changes the prediction by "
                 "more than 25% of its mean - a slider that jumps around would read as broken"),
]
c.save(pd.DataFrame(rows), out_dir / "02_density_sensitivity_checks.csv")

fig, ax = c.new_figure("What-if: coagulation time vs density reading (one base batch per line)",
                        "density (g/cm3)", "coagulation time (min)")
for batch_id, group in sweeps.groupby("base_batch"):
    ax.plot(group.sort_values("density_g_cm3")["density_g_cm3"], group.sort_values("density_g_cm3")["coagulation_time_min"],
            color=c.ORANGE, alpha=0.25, linewidth=1)
c.save_figure(fig, fig_dir / "02_density_vs_time.png")
