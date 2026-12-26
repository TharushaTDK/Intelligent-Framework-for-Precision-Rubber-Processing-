# Component 3 (smokehouse) - validation with past data

These scripts only **read** the past dataset and the deployed models. They write
only inside this folder and do not use the database, backend server or app.

| Folder | Question |
|---|---|
| `trend_validation` | Does the predicted drying time follow the real drying trend? |
| `priority_validation` | Are risky hours, episodes and layers put first? |
| `scenario_validation` | Do "what if temperature/humidity changes" responses agree with history? |

## Run (PowerShell, from the `Project` folder)

```powershell
.\.venv\Scripts\python.exe .\experiment\component_3_smokehouse\validation\run_all_validations.py
```

To run single steps, run `00_prepare_validation_inputs.py` first, then the
numbered scripts of a folder in order.

Results: `outputs/*_final_summary.md` (start here), other `outputs/*.csv`
(details) and `figures/*.png` in each folder. Re-running overwrites them.

## Method

- Data: `ml-research/component_3_smokehouse/data/processed/Component3_Dataset_FeatureEngineered.csv`
  (24,463 readings, 12 completed batches, layers L1-L3).
- The deployed models were fitted on 10 of these batches. To stay fair, each
  batch is predicted by models refitted in memory, with the same settings, on
  the other 11 batches. The deployed models are scored directly only on their
  2 held-out batches (SH01_B03, SH02_B04).
- Pass criteria are in `validation_common.py` and were fixed before the first
  run. The recall limits come from the project's model contract; the others are
  validation design choices, not published limits. `NOT MET` is a finding to
  report, not a script error.

## Limits

- The dataset is **synthetic/simulated**, not field measurements.
- 12 batches and 2 smokehouses are a small sample.
- Scenario results are associations, not proof of cause.
- Fire risk is experimental decision support, not a fire alarm.
