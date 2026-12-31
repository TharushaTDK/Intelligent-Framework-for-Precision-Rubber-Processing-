# Component 2 (latex coagulation) - validation with past data

These scripts only **read** the past dataset and the deployed Component 2 models
and service logic. They write only inside this folder and never touch the
project's own `rubber_research` database, backend server or app -
`stock_validation` is the one exception, and it only ever talks to a throwaway
Postgres database it creates on the same Postgres server, then drops, just for
that run. Nothing outside `experiment/component_2_coagulation/` is changed by
running them.

| Folder | Question |
|---|---|
| `accuracy_validation` | Do the deployed Model 1 (water/acid) and Model 2 (coagulation time) still predict the held-out test batches as well as the research model card says, both on their own and chained together as the real app does? |
| `alert_validation` | Do the deployed "10 s" alert schedule and the liquid/thickening/setting/ready stage display fire and switch at the times their own spec says they should? |
| `whatif_validation` | When the "Plan Your Batch" what-if slider moves the latex volume or the density reading, does the recommendation change in the direction the historical data supports? |
| `stock_validation` | Does the acid stock math (average usage, batches left, low-stock warnings) and the batch status workflow (recommended/in_progress/completed/cancelled, acid deduction) behave correctly? |

## Setup

These scripts import the real backend code (`backend.app.ml.component_2_coagulation`,
`backend.app.services.coagulation_service`) to read the deployed models and
logic. Install the backend's own dependencies once, in any Python 3.11+
environment:

```powershell
pip install -r ..\..\..\backend\requirements.txt matplotlib
```

`stock_validation` also needs the project's Postgres container running, since
it creates (and drops) a throwaway database on that server:

```powershell
docker compose up -d postgres
```

The other three folders (`accuracy_validation`, `alert_validation`,
`whatif_validation`) never open a database connection and don't need this.

## Run (from this `validation` folder)

```powershell
python run_all_validations.py
```

To run a single folder, run its `scripts/*.py` files in order (01, 02, 03, ...).

Results: `outputs/*_final_summary.md` in each folder (start here, this is the
text file for the research paper), other `outputs/*.csv` (details) and
`figures/*.png`. Re-running overwrites them.

## Method

- Data: `ml-research/component_2_coagulation/data/splits/Component2_Test.csv`
  (372 batches, the project's own held-out test split) and
  `data/processed/latex_coagulation_dataset_final.csv` (2,476 batches) for the
  what-if direction checks. One row is one batch; there is no repeated-measures
  grouping to hold out like Component 3's multi-row batches.
- Models and service logic are loaded directly from `backend/app/ml/component_2_coagulation`
  and `backend/app/services/coagulation_service.py`, the same files the running
  app uses, hash-verified against `component2_model_metadata.json`.
- `stock_validation` is the one folder that uses a database - a throwaway Postgres
  database created on the project's own Postgres server (needs it running, e.g.
  `docker compose up -d postgres`) and dropped again at the end of the run. The
  project's own `rubber_research` database is never opened.
- Pass criteria are in `validation_common.py` and were fixed before the first
  run. The R2/MAE guardrails come from the project's own model card; the
  alert/stage/direction checks are validation design choices, not published
  limits. `NOT MET` is a finding to report, not a script error.

## Limits

- The past data is the project's own research dataset, not measurements
  collected from a working rubber estate.
- Only 2,476 batches exist, one row per batch.
- The what-if direction checks compare against a single dataset-wide
  correlation, not a controlled experiment.
- Coagulation time outputs are decision support for the farmer, not a
  replacement for checking that the coagulum is actually firm.
