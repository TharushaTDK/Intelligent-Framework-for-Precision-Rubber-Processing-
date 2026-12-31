# Component 2 alert and stage validation - final summary

Checks met: **12 of 12**

| Check | Value | Criterion | Result | Note |
|---|---|---|---|---|
| alerts_after_start | 1.0000 | >= 100% | PASS | 480 of 480 cases |
| alert_spacing_exact | 1.0000 | >= 100% | PASS | 480 of 480 cases |
| alert_count_matches_formula | 1.0000 | >= 100% | PASS | 480 of 480 cases |
| due_alert_at_expected_time | 1.0000 | >= 100% | PASS | 480 of 480 cases |
| is_past_flag_correct | 1.0000 | >= 100% | PASS | 480 of 480 cases |
| progress_percent_correct | 1.0000 | >= 100% | PASS | 480 of 480 cases |
| time_remaining_hours_correct | 1.0000 | >= 100% | PASS | 480 of 480 cases |
| is_due_flag_correct | 1.0000 | >= 100% | PASS | 480 of 480 cases |
| next_alert_overdue_formula | 1.0000 | >= 100% | PASS | 480 of 480 cases |
| stage_matches_spec_on_grid | 1.0000 | >= 100% | PASS | 1501 of 1501 grid points |
| stage_matches_spec_at_boundaries | 1.0000 | >= 100% | PASS | 9 of 9 boundary points |
| stage_number_never_goes_backwards | 1.0000 | >= 1.0 | PASS |  |

## Limits of this evidence

- The past data is the project's own research dataset, not measurements collected from a working rubber estate.
- Only 2,476 batches exist, one row per batch; there is no repeated-measures structure to hold out by group, so the project's own train/validation/test split is used as given.
- The deployed models are frozen artifacts (see component2_model_metadata.json); this suite only reads them, it does not refit or tune anything.
- Coagulation time outputs are decision support for the farmer, not a replacement for checking that the coagulum is actually firm before sheeting.
- This checks that the deployed alert/stage logic matches its own written spec (timing formulas, stage thresholds) across many in-progress batches built from real model predictions; it does not measure whether farmers actually notice or act on an alert.
