# Component 2 accuracy validation - final summary

Checks met: **14 of 14**

| Check | Value | Criterion | Result | Note |
|---|---|---|---|---|
| water_amount_L_R2 | 0.9788 | >= 0.9 | PASS |  |
| water_amount_L_MAE | 0.0761 | <= 0.15 L | PASS |  |
| water_amount_L_matches_model_card_MAE | 0.0761 | within 10% of 0.0761 | PASS | reproduced=0.0761, card=0.0761 |
| water_amount_L_matches_model_card_R2 | 0.9788 | within 10% of 0.9788 | PASS | reproduced=0.9788, card=0.9788 |
| prepared_1pct_formic_acid_solution_mL_R2 | 0.9754 | >= 0.9 | PASS |  |
| prepared_1pct_formic_acid_solution_mL_MAE | 6.4053 | <= 15.0 mL | PASS |  |
| prepared_1pct_formic_acid_solution_mL_matches_model_card_MAE | 6.4053 | within 10% of 6.4053 | PASS | reproduced=6.4053, card=6.4053 |
| prepared_1pct_formic_acid_solution_mL_matches_model_card_R2 | 0.9754 | within 10% of 0.9754 | PASS | reproduced=0.9754, card=0.9754 |
| time_isolated_R2 | 0.9343 | >= 0.85 | PASS |  |
| time_isolated_MAE | 9.3050 | <= 20.0 min | PASS |  |
| time_end_to_end_R2 | 0.9272 | >= 0.85 | PASS |  |
| time_end_to_end_MAE | 10.0301 | <= 20.0 min | PASS |  |
| time_isolated_matches_model_card_MAE | 9.3050 | within 10% of 9.305 | PASS | card=9.305 |
| end_to_end_extra_MAE_from_chaining | 0.7251 | <= 5 min | PASS | extra minutes of error from using Model 1's predicted water/acid instead of the farmer's actual amounts |

## Limits of this evidence

- The past data is the project's own research dataset, not measurements collected from a working rubber estate.
- Only 2,476 batches exist, one row per batch; there is no repeated-measures structure to hold out by group, so the project's own train/validation/test split is used as given.
- The deployed models are frozen artifacts (see component2_model_metadata.json); this suite only reads them, it does not refit or tune anything.
- Coagulation time outputs are decision support for the farmer, not a replacement for checking that the coagulum is actually firm before sheeting.
- Model 1 is scored on its two direct inputs (drc, latex_volume_L); Model 2 is scored both in isolation (actual water/acid as inputs, matching the model card) and end-to-end (Model 1's own prediction chained into Model 2, matching the real app flow).
