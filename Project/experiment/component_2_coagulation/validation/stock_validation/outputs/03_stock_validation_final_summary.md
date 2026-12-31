# Component 2 acid stock and batch workflow validation - final summary

Checks met: **15 of 15**

| Check | Value | Criterion | Result | Note |
|---|---|---|---|---|
| no_stock_row_message | 1.0000 | >= 1.0 | PASS | Enter how much prepared 1% acid solution you have. |
| average_batch_acid_matches_latest_N | 248.0800 | == 248.0800 | PASS | latest 10 of 14 started batches |
| batches_left_empty | 1.0000 | >= 1.0 | PASS | stock=0.0, expected_left=0, got=0 |
| low_stock_flag_empty | 1.0000 | >= 1.0 | PASS | expected=True, got=True |
| batches_left_left==0 | 1.0000 | >= 1.0 | PASS | stock=223.3, expected_left=0, got=0 |
| low_stock_flag_left==0 | 1.0000 | >= 1.0 | PASS | expected=True, got=True |
| batches_left_left==1 | 1.0000 | >= 1.0 | PASS | stock=372.1, expected_left=1, got=1 |
| low_stock_flag_left==1 | 1.0000 | >= 1.0 | PASS | expected=True, got=True |
| batches_left_left>=2 | 1.0000 | >= 1.0 | PASS | stock=1240.4, expected_left=5, got=5 |
| low_stock_flag_left>=2 | 1.0000 | >= 1.0 | PASS | expected=False, got=False |
| add_acid_stock_adds_on_top | 1.0000 | >= 1.0 | PASS | expected 1250.0, got 1250.0 |
| set_acid_stock_replaces_total | 1.0000 | >= 1.0 | PASS | expected 400.0, got 400.0 |
| transition_table_enforced_correctly | 1.0000 | >= 100% | PASS | 12 of 12 (current, target) pairs |
| start_sets_started_at_and_due_time | 1.0000 | >= 100% | PASS | 1 recommended-to-in_progress transitions |
| completion_computes_actual_time_correctly | 1.0000 | >= 100% | PASS | 1 in_progress-to-completed transitions |

## Limits of this evidence

- The past data is the project's own research dataset, not measurements collected from a working rubber estate.
- Only 2,476 batches exist, one row per batch; there is no repeated-measures structure to hold out by group, so the project's own train/validation/test split is used as given.
- The deployed models are frozen artifacts (see component2_model_metadata.json); this suite only reads them, it does not refit or tune anything.
- Coagulation time outputs are decision support for the farmer, not a replacement for checking that the coagulum is actually firm before sheeting.
- These checks run the real acid-stock and status-transition service functions against a disposable in-memory database built just for this run; the project's own database is never opened, so no real batch or stock record is read or changed.
- The acid amounts used to test the stock math are a usage history built for this check, not actual farmer batches.
