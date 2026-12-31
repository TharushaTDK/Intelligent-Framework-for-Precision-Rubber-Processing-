# step 3 - combines the what-if checks into one summary for the paper
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import validation_common as c

_, out_dir, _ = c.folders(__file__)

c.write_summary(
    out_dir, "03_whatif_validation_final_summary",
    ["01_volume_sensitivity_checks.csv", "02_density_sensitivity_checks.csv"],
    "Component 2 what-if slider validation - final summary",
    c.COMMON_LIMITS + [
        "Direction checks compare the model's local response to a single historical correlation "
        "coefficient over the whole dataset; they show the slider does not contradict the general "
        "trend, not that the exact slope is correct at every point.",
        "The density direction check uses a partial correlation (density vs. time, controlling for "
        "drc, latex_volume_L and latex_temperature_C) rather than the raw pairwise correlation, since "
        "density's effect is confounded with those other inputs. This matches the project's own "
        "ablation study (ml-research/component_2_coagulation/src/34_density_meter_contribution.py), "
        "which found density meaningfully improves Model 2 once the other inputs are accounted for.",
        "The what-if slider keeps DRC and temperature fixed at the base batch's values and only "
        "moves volume or density, matching how the 'Plan Your Batch' screen actually works.",
    ],
)
