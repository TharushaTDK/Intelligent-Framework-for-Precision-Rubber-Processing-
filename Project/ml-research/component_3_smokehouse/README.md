# Component 3 — Smokehouse drying-time and fire-risk ML research

Layer-wise prediction of **remaining drying time** (regression) and an
**experimental fire-risk level** (Normal / Warning / Critical) for rubber-sheet
smokehouses.

## Data

One dataset: `data/raw/Component3_Dataset.csv` (24,463 rows, 12 batches,
2 smokehouses, layers L1–L3, 10-minute readings). The dataset is
synthetic/simulated development data.

External context (supervisor recommendation):

- `Rain_Condition`: No Rain / Light Rain / Moderate Rain / Heavy Rain. This
  column is **generated** by `src/00_add_rain_condition.py`, a seeded
  climatological reconstruction of Sri Lanka's wet-zone south-west monsoon in
  August–September. It is not a field measurement. All layers of a smokehouse
  share the value at each time.
- **Month** is derived from `Timestamp` in Stage 07; there is no separate raw
  column. The data cover August and September only.

Shared definitions live in `src/external_context.py`, and the backend feature
builder mirrors them.

## Run order

Run from this folder with the project virtual environment:

| Stages | Purpose |
|---|---|
| `src/00_add_rain_condition.py` | add the generated rain column (deterministic) |
| `src/01`–`06` | understanding, target validation, quality, preprocessing, EDA, temporal analysis |
| `src/07`, `08` | feature engineering (incl. `Month`, `Rain_Level`), feature selection (19 features) |
| `src/09`, `10` | batch-aware split, train-only preprocessing (22 transformed features) |
| `src/regression/11`–`19` | drying-time models, tuning, selection |
| `src/classification/20`–`29` | fire-risk models, tuning, selection |
| `src/30_*`, `31`, `32`, `33` | audits, GroupKFold CV, repeat test, SHAP, research export |
| `src/classification_v2/01`–`09` | ordinal fire-risk classifier and promotion gate |
| `src/34_deploy_backend_models.py --authorized-by-owner` | authorized backend deployment |
| `src/classification_v2/10`–`12` | read-only deployment check, reload test, explainability |

Each stage checks the SHA-256 of its input against the previous stage's
output. If an earlier stage changes, update the recorded hashes before
re-running the later ones.

## Current results and limitations

See the top of `outputs/reports/component3_final_ml_model_summary.md`. In
short:

- Month and the generated rain level did not improve the models.
- The fire-risk Critical recall (0.40) stays below the 0.50 guardrail.
- The fire-risk model is experimental decision support, never a fire alarm.
