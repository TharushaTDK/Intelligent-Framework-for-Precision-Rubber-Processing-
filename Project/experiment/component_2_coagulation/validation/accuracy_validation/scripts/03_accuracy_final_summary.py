# step 3 - combines the accuracy checks into one summary for the paper
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import validation_common as c

_, out_dir, _ = c.folders(__file__)

c.write_summary(
    out_dir, "03_accuracy_validation_final_summary",
    ["01_water_acid_checks.csv", "02_coagulation_time_checks.csv"],
    "Component 2 accuracy validation - final summary",
    c.COMMON_LIMITS + [
        "Model 1 is scored on its two direct inputs (drc, latex_volume_L); Model 2 is scored both "
        "in isolation (actual water/acid as inputs, matching the model card) and end-to-end (Model "
        "1's own prediction chained into Model 2, matching the real app flow).",
    ],
)
