# step 2 - checks every batch status transition (recommended/in_progress/completed/cancelled) against the allowed table, on a throwaway database
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd

import validation_common as c

c.title("STEP 2 - BATCH STATUS TRANSITIONS")
_, out_dir, _ = c.folders(__file__)

service = c.load_service()

CURRENT_STATUSES = ("recommended", "in_progress", "completed", "cancelled")
TARGET_STATUSES = ("in_progress", "completed", "cancelled")  # "recommended" is never a valid target
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
DURATION_HOURS = 2.0

rows, detail = [], []

with c.memory_session() as db:

    def make_batch(current_status: str):
        base = dict(
            estate_id="VAL", latex_volume_l=1.5, drc=43.0, drc_source="manual",
            requested_water_acid=False, requested_coagulation_time=True,
            water_amount_l=3.0, prepared_1pct_formic_acid_solution_ml=200.0,
            coagulation_time_hours=DURATION_HOURS, outside_training_range=False,
            water_acid_model_version="test", coagulation_time_model_version="test",
            status=current_status, created_at=T0,
        )
        if current_status in ("in_progress", "completed"):
            base["started_at"] = T0
            base["expected_completion_at"] = T0 + timedelta(hours=DURATION_HOURS)
        if current_status == "completed":
            base["completed_at"] = T0 + timedelta(hours=DURATION_HOURS, minutes=10)
            base["actual_coagulation_time_hours"] = (base["completed_at"] - base["started_at"]).total_seconds() / 3600
        rec = service.CoagulationRecommendation(**base)
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return rec

    for current in CURRENT_STATUSES:
        for target in TARGET_STATUSES:
            rec = make_batch(current)
            expected_allowed = target in service.ALLOWED_TRANSITIONS.get(current, set())
            changed_at = (rec.started_at if rec.started_at else T0) + timedelta(hours=DURATION_HOURS, minutes=5)
            try:
                updated = service.update_recommendation_status(
                    db, rec.id, service.CoagulationStatusUpdate(status=target, changed_at=changed_at))
                succeeded = True
            except service.CoagulationServiceError:
                succeeded = False
                updated = None
            detail.append({
                "current_status": current, "target_status": target,
                "expected_allowed": expected_allowed, "succeeded": succeeded,
                "matches_expectation": succeeded == expected_allowed,
            })
            if expected_allowed and succeeded and target == "in_progress":
                detail[-1]["started_at_correct"] = updated.started_at == changed_at
                expected_due = changed_at + timedelta(hours=DURATION_HOURS)
                detail[-1]["expected_completion_correct"] = updated.expected_completion_at == expected_due
            if expected_allowed and succeeded and target == "completed":
                expected_actual = (changed_at - updated.started_at).total_seconds() / 3600
                detail[-1]["actual_time_correct"] = abs(updated.actual_coagulation_time_hours - expected_actual) < 1e-9

detail = pd.DataFrame(detail)
c.save(detail, out_dir / "02_status_transition_detail.csv")

rows.append(c.check("transition_table_enforced_correctly", detail["matches_expectation"].mean(),
                     f">= {c.CRITERIA['exact_match_share']:.0%}",
                     detail["matches_expectation"].mean() >= c.CRITERIA["exact_match_share"],
                     note=f"{int(detail['matches_expectation'].sum())} of {len(detail)} (current, target) pairs"))
started_rows = detail[detail["started_at_correct"].notna()] if "started_at_correct" in detail else detail.iloc[0:0]
if len(started_rows):
    rows.append(c.check("start_sets_started_at_and_due_time", started_rows["started_at_correct"].mean(),
                         f">= {c.CRITERIA['exact_match_share']:.0%}", started_rows["started_at_correct"].all(),
                         note=f"{len(started_rows)} recommended-to-in_progress transitions"))
completed_rows = detail[detail["actual_time_correct"].notna()] if "actual_time_correct" in detail else detail.iloc[0:0]
if len(completed_rows):
    rows.append(c.check("completion_computes_actual_time_correctly", completed_rows["actual_time_correct"].mean(),
                         f">= {c.CRITERIA['exact_match_share']:.0%}", completed_rows["actual_time_correct"].all(),
                         note=f"{len(completed_rows)} in_progress-to-completed transitions"))

c.save(pd.DataFrame(rows), out_dir / "02_status_transition_checks.csv")
