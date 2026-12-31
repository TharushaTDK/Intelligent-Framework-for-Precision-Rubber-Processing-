# Component 2 what-if slider validation - final summary

Checks met: **4 of 4**

| Check | Value | Criterion | Result | Note |
|---|---|---|---|---|
| water_increases_with_volume | 1.0000 | >= 0.7 | PASS | 30 of 30 base batches, matches historical correlation 0.979 |
| acid_increases_with_volume | 1.0000 | >= 0.7 | PASS | 30 of 30 base batches, matches historical correlation 0.559 |
| density_direction_matches_history | 1.0000 | >= 0.7 | PASS | 30 of 30 base batches, historical partial correlation -0.559 (raw correlation -0.094) |
| density_response_is_smooth | 1.0000 | >= 0.80 | PASS | share of base batches where no single 0.0005 density step changes the prediction by more than 25% of its mean - a slider that jumps around would read as broken |

## Limits of this evidence

- The past data is the project's own research dataset, not measurements collected from a working rubber estate.
- Only 2,476 batches exist, one row per batch; there is no repeated-measures structure to hold out by group, so the project's own train/validation/test split is used as given.
- The deployed models are frozen artifacts (see component2_model_metadata.json); this suite only reads them, it does not refit or tune anything.
- Coagulation time outputs are decision support for the farmer, not a replacement for checking that the coagulum is actually firm before sheeting.
- Direction checks compare the model's local response to a single historical correlation coefficient over the whole dataset; they show the slider does not contradict the general trend, not that the exact slope is correct at every point.
- The density direction check uses a partial correlation (density vs. time, controlling for drc, latex_volume_L and latex_temperature_C) rather than the raw pairwise correlation, since density's effect is confounded with those other inputs. This matches the project's own ablation study (ml-research/component_2_coagulation/src/34_density_meter_contribution.py), which found density meaningfully improves Model 2 once the other inputs are accounted for.
- The what-if slider keeps DRC and temperature fixed at the base batch's values and only moves volume or density, matching how the 'Plan Your Batch' screen actually works.
