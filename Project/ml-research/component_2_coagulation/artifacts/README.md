# Component 2 artifacts

This folder has the two trained models and the files you need to use or check them.
Everything here is produced by `src/32_export_final_models.py`, so if you retrain, run
that script again and this folder gets refreshed.

## What's in here

- `models/model_1_water_acid_best.joblib`: XGBoost model. Give it `drc` and `latex_volume_L`
  and it returns water (L) and prepared 1% formic acid solution (mL).
- `models/model_2_coagulation_time_best.joblib`: XGBoost model. Takes `drc`, `latex_volume_L`,
  `water_amount_L`, `prepared_1pct_formic_acid_solution_mL`, the density meter reading
  `diluted_latex_density_g_cm3` and `latex_temperature_C`, returns coagulation time in minutes,
  also shown as hours and minutes.
- `model_card.json`: algorithm, inputs, targets, CV score, validation and test scores,
  library versions and a SHA256 hash for each model file.
- `input_schema.json`: min, max, mean and median of every input in the training data.
- `requirements-lock.txt`: exact library versions used for training. Joblib files can fail
  to load on a different scikit-learn version, so install these if you get load errors.
- `metrics/`: validation and test scores, test predictions vs. actual values, the algorithm
  comparison tables and SHAP feature importance.
- `plots/`: predicted vs. actual and residual plots for each target, plus SHAP bar charts.
- `predict.py` and `sample_input.csv`: a quick way to run both models.

## Trying it out

```
cd artifacts
python predict.py sample_input.csv
```

Model 1 suggests the water and acid, then model 2 estimates the coagulation time from
those amounts and the density reading of the latex and water mixture. Rows with any input
outside the training range get flagged, because predictions there are less reliable.

## Results

Trained on 1,733 batches, checked on 371 validation and 372 test batches.

| Target | Split | MAE | RMSE | R² |
|---|---|---|---|---|
| water_amount_L | validation | 0.08 | 0.10 | 0.977 |
| water_amount_L | test | 0.08 | 0.10 | 0.979 |
| prepared_1pct_formic_acid_solution_mL | validation | 5.81 | 7.46 | 0.981 |
| prepared_1pct_formic_acid_solution_mL | test | 6.41 | 8.35 | 0.975 |
| coagulation_time_minutes | validation | 9.14 | 11.65 | 0.935 |
| coagulation_time_minutes | test | 9.31 | 12.60 | 0.934 |

Model 1 explains about 98 % of the variation in water and acid. Model 2 is off by about
9 minutes on average and explains about 93 % of the variation in coagulation time.

These numbers show the pipeline works. They aren't proof of how the models will do on
real factory batches.
