# step 1 - checks the deployed 10 s alert schedule and timer fields against an independent spec derivation
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

c.title("STEP 1 - ALERT SCHEDULE TIMING, AGAINST REAL PREDICTED DURATIONS")
_, out_dir, _ = c.folders(__file__)

models = c.load_deployed_models()
service = c.load_service()
test = c.read_test_split().sample(n=60, random_state=c.SEED).reset_index(drop=True)

features = list(models.metadata.coagulation_time_features)
wa = np.asarray(models.water_acid.predict(test[list(models.metadata.water_acid_features)]))
chained = test[features].copy()
chained["water_amount_L"] = wa[:, 0]
chained["prepared_1pct_formic_acid_solution_mL"] = wa[:, 1]
pred_hours = np.asarray(models.coagulation_time.predict(chained)).reshape(-1) / 60
print(f"  batches: {len(test)} | predicted durations: {pred_hours.min():.2f}-{pred_hours.max():.2f} h "
      f"| alert interval: {service.ALERT_INTERVAL_SECONDS} s")

now = datetime.now(timezone.utc)
STEP = timedelta(seconds=service.ALERT_INTERVAL_SECONDS)

# how far into (or past) the batch "now" is, as a share of the predicted duration
ELAPSED_SHARES = [0.0, 0.1, 0.25, 0.6, 0.9, 1.0, 1.2, 1.8]

rows, detail = [], []
for i, hours in enumerate(pred_hours):
    duration = timedelta(hours=float(hours))
    started = now - timedelta(hours=10)  # fixed, arbitrary start far enough in the past
    due = started + duration
    for share in ELAPSED_SHARES:
        moment = started + duration * share
        record = c.make_record(
            id=i, estate_id="VAL", latex_volume_l=float(test.loc[i, "latex_volume_L"]),
            drc=float(test.loc[i, "drc"]), drc_source="manual",
            diluted_latex_density_g_cm3=float(test.loc[i, "diluted_latex_density_g_cm3"]),
            latex_temperature_c=float(test.loc[i, "latex_temperature_C"]),
            requested_water_acid=True, requested_coagulation_time=True,
            water_amount_l=float(chained.loc[i, "water_amount_L"]),
            prepared_1pct_formic_acid_solution_ml=float(chained.loc[i, "prepared_1pct_formic_acid_solution_mL"]),
            coagulation_time_hours=float(hours), outside_training_range=False,
            water_acid_model_version=models.metadata.water_acid_version,
            coagulation_time_model_version=models.metadata.coagulation_time_version,
            status="in_progress", created_at=started, started_at=started,
            expected_completion_at=due,
        )
        response = service.to_response(record, now=moment)
        alerts = response.alerts
        progress_alerts = [a for a in alerts if a.type == "progress"]
        due_alerts = [a for a in alerts if a.type == "due"]

        # 1. every progress alert must be strictly after the start, spaced by exactly one interval
        starts_ok = all(a.alert_at > started for a in progress_alerts)
        gaps = [(b.alert_at - a.alert_at) for a, b in zip(progress_alerts, progress_alerts[1:])]
        spacing_ok = all(g == STEP for g in gaps)

        # 2. independent count: number of k>=1 with started + k*step < due
        delta = (due - started).total_seconds()
        step_s = STEP.total_seconds()
        expected_count = int(math.floor((delta - 1e-6) / step_s))
        count_ok = len(progress_alerts) == expected_count

        # 3. exactly one due alert, exactly at the expected completion time
        due_ok = len(due_alerts) == 1 and due_alerts[0].alert_at == due

        # 4. is_past matches alert_at <= moment, independently recomputed
        is_past_ok = all(a.is_past == (a.alert_at <= moment) for a in alerts)

        # 5. progress percent matches an independent recomputation
        total = (due - started).total_seconds()
        expected_pct = min(max((moment - started).total_seconds() / total, 0.0), 1.0) * 100 if total > 0 else 100.0
        pct_ok = response.progress_pct is not None and abs(response.progress_pct - expected_pct) < 1e-6

        # 5b. time_remaining_hours matches an independent recomputation (the on-screen timer)
        expected_remaining = max((due - moment).total_seconds() / 3600, 0.0)
        remaining_ok = response.time_remaining_hours is not None and abs(response.time_remaining_hours - expected_remaining) < 1e-9

        # 5c. is_due matches moment >= due, independently recomputed
        is_due_ok = response.is_due == (moment >= due)

        # 6. when overdue, next_alert_at must be the smallest due + p*step that is still in the future
        next_ok = True
        if moment >= due:
            p_min = math.floor((moment - due).total_seconds() / step_s) + 1
            expected_next = due + p_min * STEP
            next_ok = response.next_alert_at == expected_next

        detail.append({
            "batch": i, "elapsed_share": share, "predicted_hours": hours,
            "progress_alerts": len(progress_alerts), "expected_count": expected_count,
            "starts_ok": starts_ok, "spacing_ok": spacing_ok, "count_ok": count_ok,
            "due_ok": due_ok, "is_past_ok": is_past_ok, "pct_ok": pct_ok,
            "remaining_ok": remaining_ok, "is_due_ok": is_due_ok, "next_ok": next_ok,
        })

detail = pd.DataFrame(detail)
c.save(detail, out_dir / "01_alert_schedule_detail.csv")

n = len(detail)
for column, name in (
    ("starts_ok", "alerts_after_start"), ("spacing_ok", "alert_spacing_exact"),
    ("count_ok", "alert_count_matches_formula"), ("due_ok", "due_alert_at_expected_time"),
    ("is_past_ok", "is_past_flag_correct"), ("pct_ok", "progress_percent_correct"),
    ("remaining_ok", "time_remaining_hours_correct"), ("is_due_ok", "is_due_flag_correct"),
    ("next_ok", "next_alert_overdue_formula"),
):
    share = detail[column].mean()
    rows.append(c.check(name, share, f">= {c.CRITERIA['exact_match_share']:.0%}",
                         share >= c.CRITERIA["exact_match_share"], note=f"{int(detail[column].sum())} of {n} cases"))

c.save(pd.DataFrame(rows), out_dir / "01_alert_schedule_checks.csv")
