# step 1 - checks the real acid stock math (average usage, batches left, low-stock message) on a throwaway database
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

c.title("STEP 1 - ACID STOCK MATH (average usage, batches left, messages)")
_, out_dir, _ = c.folders(__file__)

service = c.load_service()
now = datetime.now(timezone.utc)
rows = []

with c.memory_session() as db:
    # a fresh database has no stock row yet
    status = service.acid_stock_status(db)
    rows.append(c.check("no_stock_row_message", float(status.stock_mL is None), ">= 1.0",
                         status.stock_mL is None and not status.low_stock,
                         note=status.message))

    # started batches with known acid_used_ml - the average must match an independent mean of
    # the latest ACID_AVERAGE_BATCHES, ordered by started_at, newest first
    acid_values = np.round(np.linspace(150, 300, 14), 1)
    for i, acid in enumerate(acid_values):
        rec = service.CoagulationRecommendation(
            estate_id="VAL", latex_volume_l=1.5, drc=43.0, drc_source="manual",
            requested_water_acid=True, requested_coagulation_time=False,
            water_amount_l=3.0, prepared_1pct_formic_acid_solution_ml=float(acid),
            outside_training_range=False, water_acid_model_version="test", status="in_progress",
            created_at=now - timedelta(days=len(acid_values) - i), started_at=now - timedelta(days=len(acid_values) - i),
            acid_used_ml=float(acid),
        )
        db.add(rec)
    db.commit()

    expected_average = float(np.mean(acid_values[-service.ACID_AVERAGE_BATCHES:]))
    status = service.acid_stock_status(db)
    rows.append(c.check("average_batch_acid_matches_latest_N", status.average_batch_acid_mL, f"== {expected_average:.4f}",
                         abs(status.average_batch_acid_mL - expected_average) < 1e-6,
                         note=f"latest {service.ACID_AVERAGE_BATCHES} of {len(acid_values)} started batches"))

    stock_cases = [
        (0.0, True, "empty"), (expected_average * 0.9, True, "left==0"),
        (expected_average * 1.5, True, "left==1"), (expected_average * 5, False, "left>=2"),
    ]
    for stock_ml, expect_low, label in stock_cases:
        service.set_acid_stock(db, stock_ml)
        status = service.acid_stock_status(db)
        expected_left = int(np.floor(stock_ml / expected_average)) if expected_average else None
        expected_low = stock_ml <= 0 or (expected_left is not None and expected_left <= 1)
        rows.append(c.check(f"batches_left_{label}", float(status.batches_left == expected_left), ">= 1.0",
                             status.batches_left == expected_left,
                             note=f"stock={stock_ml:.1f}, expected_left={expected_left}, got={status.batches_left}"))
        rows.append(c.check(f"low_stock_flag_{label}", float(status.low_stock == expected_low), ">= 1.0",
                             status.low_stock == expected_low and expected_low == expect_low,
                             note=f"expected={expected_low}, got={status.low_stock}"))

    # add_acid_stock adds on top of what is left, set_acid_stock replaces the total
    service.set_acid_stock(db, 1000.0)
    service.add_acid_stock(db, 250.0)
    after_add = service.acid_stock_status(db).stock_mL
    rows.append(c.check("add_acid_stock_adds_on_top", float(after_add == 1250.0), ">= 1.0", after_add == 1250.0,
                         note=f"expected 1250.0, got {after_add}"))
    service.set_acid_stock(db, 400.0)
    after_set = service.acid_stock_status(db).stock_mL
    rows.append(c.check("set_acid_stock_replaces_total", float(after_set == 400.0), ">= 1.0", after_set == 400.0,
                         note=f"expected 400.0, got {after_set}"))

c.save(pd.DataFrame(rows), out_dir / "01_acid_stock_checks.csv")
