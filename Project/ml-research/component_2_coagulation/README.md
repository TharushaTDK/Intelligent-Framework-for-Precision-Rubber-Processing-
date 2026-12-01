# Component 2 — Latex Coagulation Recommendation

## Component 1 and Component 2

| | Component 1 | Component 2 |
|---|---|---|
| When | Before tapping | After the latex is collected |
| Data | Weather at the location | DRC from Component 1, latex volume and a **density meter reading** of the prepared mixture |
| Output | DRC of the latex | Water, 1% formic acid solution and coagulation time |

Component 2 does not predict DRC. It takes the DRC that Component 1 gives for the chosen location as
an input. The density meter is Component 2's own measuring instrument, used on the latex and water
mixture the farmer has actually prepared.

## How a batch is processed

1. The farmer picks the location on the map and enters the latex volume. Component 1 gives the DRC.
2. **Model 1** recommends the water and the prepared 1% formic acid solution.
3. The farmer adds the water to the latex, mixes it well and measures the mixture with the density meter.
4. **Model 2** predicts the coagulation time from the density reading, the temperature (weather from
   Component 1) and the batch values.
5. The acid is added only after the density reading, then the timer starts.

## Density meter reading

| | |
|---|---|
| Instrument | Digital density meter (or latex hydrometer), reading in g/cm³ to 4 decimals |
| When | After the water is mixed into the latex, before the acid is added |
| Why before the acid | Once the acid is in, the latex starts to set and the reading is no longer correct |
| Column | `diluted_latex_density_g_cm3` |
| Usual range | 0.983 – 0.991 g/cm³ |

The reading shows the real state of the mixture in the pan, including how well it was mixed and how
accurately the latex and water were measured. Every reading is saved with its batch.

## Raw data

The raw CSV (`data/raw/latex_coagulation_dataset_raw.csv`) has 2,614 rows and 16 columns. Its data
quality issues are handled in step 4 (`src/04_preprocessing.py`):

| Issue | Rows | Handling |
|---|---|---|
| Unwanted columns (`Unnamed: 0`, `entry_no`, `recorded_by`, `weather_note`, `tank_no`, `remarks`) | all | dropped |
| Units inside numbers (`44.9 %`, `1.5 L`, `0.9871 g/cm³`, `222 mL`, `28.7 °C`, `205 min`), extra spaces and lower case in `batch_id`, mixed date formats | many | cleaned |
| Density written in kg/m³ (`987.1` instead of `0.9871`) | 12 | converted to g/cm³ |
| Duplicate entries | 52 | removed |
| Empty `drc` | 259 | filled from the ready-reckoner chart (see below) |
| Other missing or unreadable values | 63 | removed (targets are not filled in) |
| Impossible values (non-positive Metrolac reading, volume, acid or time, temperature outside 15–35 °C, negative water, density outside 0.95–1.05 g/cm³) | 23 | removed |

Each removed row and its reason is listed in `outputs/reports/04_removed_rows.csv`.

The cleaned dataset (`data/processed/latex_coagulation_dataset_final.csv`, 2,476 rows) carries
`batch_id`, `record_date`, `metrolac_reading`, `latex_temperature_C`, `drc`, `latex_volume_L`,
`water_amount_L`, `diluted_latex_density_g_cm3`, `prepared_1pct_formic_acid_solution_mL`,
`coagulation_time_minutes`. `metrolac_reading` is only used to fill an empty `drc`. In the deployed
system `drc` comes from Component 1 and the temperature from the Component 1 weather data.

## DRC from the Metrolac reading

`drc` is worked out with the temperature corrected Metrolac ready-reckoner chart (Table 1 of
Kudaligama et al., 2014, Journal of the Rubber Research Institute of Sri Lanka 94, 1-8; latex
diluted 1:2 with water). The chart is stored in `src/drc_ready_reckoner.py`. The temperature is
interpolated between the chart columns. The chart rises by a constant 0.02 per 10 Metrolac units,
so readings above 150 (this dataset has 155 – 183) follow the same straight line. The temperatures
(26.8 – 31.9 °C) are inside the chart range. The resulting DRC is 40.9 – 46.9 %.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Data understanding | `01_data_understanding.py` | overview and column summary of the raw data |
| 2. Target validation | `02_target_validation.py` | target and input column checks |
| 3. Data quality analysis | `03_data_quality_analysis.py` | issues found in the raw data, including density range |
| 4. Preprocessing | `04_preprocessing.py` | cleaned final dataset with every `drc` filled |
| 5. EDA | `05_eda.py` | statistics, correlations, distribution plots |
| 6. Temporal analysis | `06_temporal_layer_analysis.py` | monthly summary |
| 7. Feature engineering | `07_feature_engineering.py` | modelling table |
| 8. Feature selection | `08_feature_analysis_selection.py` | feature and target correlations |
| 9. Batch aware split | `09_batch_aware_split.py` | train 1,733 / validation 371 / test 372 (70/15/15, no batch in two sets) |
| 10. Train only preprocessing | `10_train_only_preprocessing.py` | imputer and scaler fitted on train data only |
| 19. Model 1 selection | `regression_water_acid/19_final_selection.py` | best water and acid model |
| 28. Model 2 selection | `regression_coagulation_time/28_final_selection.py` | best coagulation time model |
| 29. Group cross validation | `29_group_cross_validation.py` | algorithm comparison |
| 30. Final test evaluation | `30_final_test_evaluation.py` | test metrics and predictions |
| 31. SHAP | `31_shap_explainability.py` | feature importance |
| 32. Export models | `32_export_final_models.py` | final model files in `artifacts/` |
| 33. Backend runtime export | `33_export_backend_runtime.py` | model files for the backend |
| 34. Density meter contribution | `34_density_meter_contribution.py` | Model 2 with and without the density reading |

The pipeline is run with the library versions in `artifacts/requirements-lock.txt`, the same ones
the backend uses, so step 33 reproduces the research predictions exactly.

## Models

| | Model 1 — Water & Acid Amount | Model 2 — Coagulation Time |
|---|---|---|
| Inputs | `drc`, `latex_volume_L` | `drc`, `latex_volume_L`, `water_amount_L`, `prepared_1pct_formic_acid_solution_mL`, `diluted_latex_density_g_cm3`, `latex_temperature_C` |
| Targets | `water_amount_L`, `prepared_1pct_formic_acid_solution_mL` | `coagulation_time_minutes` |
| Algorithm | XGBoost | XGBoost |
| Runs | before the water is added | after the density reading |

Where each input comes from in the app:

| Input | Source |
|---|---|
| `drc` | Component 1, for the chosen location |
| `latex_volume_L` | typed by the farmer |
| `water_amount_L`, `prepared_1pct_formic_acid_solution_mL` | Model 1 output |
| `diluted_latex_density_g_cm3` | density meter, typed by the farmer |
| `latex_temperature_C` | Component 1 weather at the chosen location |

Training data range: DRC 40.9 – 46.9 %, latex volume 1.0 – 2.0 L, water 1.8 – 4.4 L, acid
solution 102 – 507 mL, density 0.9827 – 0.9905 g/cm³, temperature 26.8 – 31.9 °C. Inputs outside
this range are flagged as less reliable.

## Algorithm selection (5-fold cross validation on the training split, mean MAE)

| Algorithm | Model 1 — Water & Acid | Model 2 — Coagulation Time (min) |
|---|---|---|
| XGBoost | **3.05** | **9.43** |
| Huber | – | 9.85 |
| Ridge | 4.53 | 9.98 |
| LinearRegression | 4.54 | 9.98 |
| RANSAC | – | 10.10 |
| RandomForest | 3.25 | 10.42 |
| ExtraTrees | 3.24 | 10.70 |
| KNN | – | 11.23 |
| SVR | – | 14.60 |

The algorithm with the lowest error was selected for each model.

## Final accuracy

These are regression models, so they are measured with MAE, RMSE and R². Accuracy is given as
100 % − mean absolute percentage error.

Summary (test set, 372 records):

| | Model 1 — Water & Acid | Model 2 — Coagulation Time |
|---|---|---|
| Best algorithm | XGBoost | XGBoost |
| Accuracy | water 97.4 %, acid 97.2 % | 95.5 % |
| Average error | ±0.08 L water, ±6.4 mL acid | ±9.3 min |
| R² | water 0.979, acid 0.975 | 0.934 |

Detailed results:

| Target | Split | MAE | RMSE | R² |
|---|---|---|---|---|
| water_amount_L | validation | 0.08 L | 0.10 L | 0.977 |
| water_amount_L | **test** | **0.08 L** | **0.10 L** | **0.979** |
| prepared_1pct_formic_acid_solution_mL | validation | 5.81 mL | 7.46 mL | 0.981 |
| prepared_1pct_formic_acid_solution_mL | **test** | **6.41 mL** | **8.35 mL** | **0.975** |
| coagulation_time_minutes | validation | 9.1 min | 11.7 min | 0.935 |
| coagulation_time_minutes | **test** | **9.3 min** | **12.6 min** | **0.934** |

- Model 1 explains about 98 % of the variation in water and acid.
- Model 2 explains about 93 % of the variation in coagulation time, with an average error of
  about 9 minutes. The model works in minutes; predicted times are shown as hours and minutes
  (for example 121 minutes is shown as 2 hours 1 minute).
- Validation and test results are close, so the models do not overfit.

## What the density meter adds (step 34)

Model 2 trained with the same algorithm and settings, only the inputs change (test set):

| Model 2 inputs | MAE | RMSE | R² | Accuracy |
|---|---|---|---|---|
| without density meter | 16.5 min | 21.3 min | 0.812 | 92.1 % |
| with temperature only | 11.9 min | 15.7 min | 0.898 | 94.3 % |
| **with density meter and temperature** | **9.3 min** | **12.6 min** | **0.934** | **95.5 %** |

The density reading lowers the average time error from 11.9 to 9.3 minutes on top of the
temperature, and from 16.5 to 9.3 minutes against the batch values alone.

## Artifacts

The trained models, model card, input schema, metrics and plots are in `artifacts/`.
See `artifacts/README.md` for details and how to run a prediction.
