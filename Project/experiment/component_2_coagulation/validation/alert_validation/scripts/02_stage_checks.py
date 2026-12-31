# step 2 - checks the deployed stage display switches at the right progress share and never goes backwards
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

c.title("STEP 2 - COAGULATION STAGE BOUNDARIES")
_, out_dir, _ = c.folders(__file__)

service = c.load_service()


def expected_stage_number(progress: float) -> int:
    # liquid < 0.25 <= thickening < 0.60 <= setting < 1.00 <= ready
    if progress < 0.25:
        return 1
    if progress < 0.60:
        return 2
    if progress < 1.00:
        return 3
    return 4


grid = np.round(np.linspace(0.0, 1.5, 1501), 6)
rows = []
for progress in grid:
    stage = service.coagulation_stage(float(progress))
    rows.append({"progress": progress, "stage_number": stage.number, "stage_key": stage.key,
                 "expected_number": expected_stage_number(progress)})

detail = pd.DataFrame(rows)
detail["match"] = detail["stage_number"] == detail["expected_number"]
c.save(detail, out_dir / "02_stage_boundary_detail.csv")

# exact boundary points: just below / at / just above each threshold
boundary_points = []
for threshold in (0.25, 0.60, 1.00):
    for offset, label in ((-0.001, "below"), (0.0, "at"), (0.001, "above")):
        progress = threshold + offset
        stage = service.coagulation_stage(progress)
        boundary_points.append({
            "threshold": threshold, "side": label, "progress": progress,
            "stage_number": stage.number, "expected_number": expected_stage_number(progress),
        })
boundary = pd.DataFrame(boundary_points)
boundary["match"] = boundary["stage_number"] == boundary["expected_number"]
c.save(boundary, out_dir / "02_stage_boundary_points.csv")

monotonic_ok = (detail["stage_number"].diff().dropna() >= 0).all()

checks = [
    c.check("stage_matches_spec_on_grid", detail["match"].mean(), f">= {c.CRITERIA['exact_match_share']:.0%}",
            detail["match"].mean() >= c.CRITERIA["exact_match_share"],
            note=f"{int(detail['match'].sum())} of {len(detail)} grid points"),
    c.check("stage_matches_spec_at_boundaries", boundary["match"].mean(), f">= {c.CRITERIA['exact_match_share']:.0%}",
            boundary["match"].mean() >= c.CRITERIA["exact_match_share"],
            note=f"{int(boundary['match'].sum())} of {len(boundary)} boundary points"),
    c.check("stage_number_never_goes_backwards", float(monotonic_ok), ">= 1.0", bool(monotonic_ok)),
]
c.save(pd.DataFrame(checks), out_dir / "02_stage_checks.csv")
