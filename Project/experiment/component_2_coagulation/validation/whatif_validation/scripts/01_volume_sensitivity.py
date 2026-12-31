# step 1 - checks the "Plan Your Batch" volume slider against the real inference function and historical direction
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

c.title("STEP 1 - VOLUME WHAT-IF SENSITIVITY, AGAINST HISTORICAL RELATIONSHIPS")
_, out_dir, fig_dir = c.folders(__file__)

service = c.load_service()
history = c.read_history()
test = c.read_test_split().sample(n=30, random_state=c.SEED).reset_index(drop=True)

# the same range and step as the mobile app's "Plan Your Batch" volume slider
VOLUME_GRID = np.round(np.arange(1.0, 2.0 + 1e-9, 0.1), 2)

rows, sweeps = [], []
for i, base in test.iterrows():
    for volume in VOLUME_GRID:
        result = service.run_coagulation_inference(
            drc=float(base["drc"]), latex_volume_L=float(volume), include_time=True,
            density=float(base["diluted_latex_density_g_cm3"]), temperature=float(base["latex_temperature_C"]),
        )
        sweeps.append({
            "base_batch": base["batch_id"], "volume_L": volume,
            "water_amount_L": result.water_amount_L,
            "acid_mL": result.prepared_1pct_formic_acid_solution_mL,
            "coagulation_time_min": result.coagulation_time_hours * 60,
        })

sweeps = pd.DataFrame(sweeps)
c.save(sweeps, out_dir / "01_volume_sweep_detail.csv")

# historical direction: does more latex volume go with more water/acid in the real data?
hist_water_slope = history[["latex_volume_L", "water_amount_L"]].corr().iloc[0, 1]
hist_acid_slope = history[["latex_volume_L", "prepared_1pct_formic_acid_solution_mL"]].corr().iloc[0, 1]
print(f"  historical correlation: volume-water={hist_water_slope:.3f}, volume-acid={hist_acid_slope:.3f}")

per_batch = []
for batch_id, group in sweeps.groupby("base_batch"):
    group = group.sort_values("volume_L")
    per_batch.append({
        "base_batch": batch_id,
        "water_monotonic": group["water_amount_L"].is_monotonic_increasing,
        "acid_monotonic": group["acid_mL"].is_monotonic_increasing,
        "water_spearman": c.spearman(group["volume_L"], group["water_amount_L"]),
    })
per_batch = pd.DataFrame(per_batch)
c.save(per_batch, out_dir / "01_volume_per_batch_direction.csv")

rows = [
    c.check("water_increases_with_volume", per_batch["water_monotonic"].mean(),
            f">= {c.CRITERIA['direction_agreement']}", per_batch["water_monotonic"].mean() >= c.CRITERIA["direction_agreement"],
            note=f"{int(per_batch['water_monotonic'].sum())} of {len(per_batch)} base batches, matches historical "
                 f"correlation {hist_water_slope:.3f}"),
    c.check("acid_increases_with_volume", per_batch["acid_monotonic"].mean(),
            f">= {c.CRITERIA['direction_agreement']}", per_batch["acid_monotonic"].mean() >= c.CRITERIA["direction_agreement"],
            note=f"{int(per_batch['acid_monotonic'].sum())} of {len(per_batch)} base batches, matches historical "
                 f"correlation {hist_acid_slope:.3f}"),
]
c.save(pd.DataFrame(rows), out_dir / "01_volume_sensitivity_checks.csv")

fig, ax = c.new_figure("What-if: water and acid vs latex volume (one base batch per line)", "latex volume (L)", "water amount (L)")
for batch_id, group in sweeps.groupby("base_batch"):
    ax.plot(group.sort_values("volume_L")["volume_L"], group.sort_values("volume_L")["water_amount_L"],
            color=c.BLUE, alpha=0.25, linewidth=1)
c.save_figure(fig, fig_dir / "01_volume_vs_water.png")
