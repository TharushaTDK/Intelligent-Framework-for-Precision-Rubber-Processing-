# step 3 - combines the alert and stage checks into one summary for the paper
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import validation_common as c

_, out_dir, _ = c.folders(__file__)

c.write_summary(
    out_dir, "03_alert_validation_final_summary",
    ["01_alert_schedule_checks.csv", "02_stage_checks.csv"],
    "Component 2 alert and stage validation - final summary",
    c.COMMON_LIMITS + [
        "This checks that the deployed alert/stage logic matches its own written spec (timing "
        "formulas, stage thresholds) across many in-progress batches built from real model "
        "predictions; it does not measure whether farmers actually notice or act on an alert.",
    ],
)
