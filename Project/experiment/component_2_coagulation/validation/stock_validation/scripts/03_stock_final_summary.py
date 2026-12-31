# step 3 - combines the acid stock and status transition checks into one summary for the paper
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import validation_common as c

_, out_dir, _ = c.folders(__file__)

c.write_summary(
    out_dir, "03_stock_validation_final_summary",
    ["01_acid_stock_checks.csv", "02_status_transition_checks.csv"],
    "Component 2 acid stock and batch workflow validation - final summary",
    c.COMMON_LIMITS + [
        "These checks run the real acid-stock and status-transition service functions against a "
        "disposable in-memory database built just for this run; the project's own database is never "
        "opened, so no real batch or stock record is read or changed.",
        "The acid amounts used to test the stock math are a usage history built for this check, not "
        "actual farmer batches.",
    ],
)
