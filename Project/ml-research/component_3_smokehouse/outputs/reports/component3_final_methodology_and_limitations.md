# Component 3 — Final Methodology & Limitations

> ## Update 2026-11-30 — external context (Month, Rain_Level): current results
>
> Following supervisor feedback, two external factors were added and **every stage
> (00–34) was re-run**. Numbers further down this document that differ from the
> table below are from the previous 17-feature run and are **superseded**.
>
> - **Rain_Condition** (No Rain / Light / Moderate / Heavy) was added to the raw
>   dataset by `src/00_add_rain_condition.py`. It is a **generated**, seeded
>   climatological reconstruction (Sri Lankan wet-zone south-west monsoon,
>   Aug–Sep), not a field measurement. Existing columns are byte-identical.
> - **Month** is derived from `Timestamp` in Stage 07 (no new raw column). The
>   data cover August and September only.
> - Stage 08 now selects **19 features** (adds `Month`, `Rain_Level`; the ordinal
>   rain level can be missing at runtime and is median-imputed). Transformed: 22.
>
> | | Previous (17 features) | Current (19 features) |
> |---|---|---|
> | Drying-time model (Stage 19) | Gradient Boosting GB_02 | XGBoost XGB_02 |
> | Drying time, GroupKFold MAE / R² | 3.128 h / 0.9860 | 3.288 h / 0.9842 |
> | Drying time, repeat-test MAE / R² | 3.756 h / 0.9835 | 3.826 h / 0.9828 |
> | Research multiclass classifier (Stage 29) | XGB_03 | XGB_04 |
> | Ordinal fire-risk, GroupKFold Macro-F1 | 0.6748 | 0.6743 |
> | Ordinal, Warning recall | 0.8117 | 0.8256 |
> | Ordinal, Critical recall (guardrail ≥ 0.50) | 0.4348 | 0.3986 |
> | Ordinal, Critical precision | 0.4027 | 0.4074 |
>
> **Interpretation.** Adding Month and the generated rain level did not improve
> the models; differences are small and within batch-level noise. SHAP gives
> both features low importance. This is expected: rain was generated without a
> link to the smokehouse readings, and month only spans two values confounded
> with batch order. The Critical-recall guardrail is still not met. The models
> were deployed to the backend by the authorized Stage 34
> (`src/34_deploy_backend_models.py`, model version
> `component3-v3-external-context`) as experimental decision support only.


**Smart Layer-Wise Rubber Smokehouse Drying-Time & Fire-Risk Prediction System**
Group J26-DS-340 — "Intelligent Framework for Precision Rubber Processing and Supply Chain Optimization"

**Status of this document:** New documentation artifact only. It does not overwrite any thesis
text, and it does not alter the frozen research results described below. It consolidates the
scientifically correct interpretation established across two read-only methodology audits
(`component3_full_methodology_audit.md`, `component3_stage09_split_robustness_audit.md`) into a
single citable summary.

---

## 1. Dataset Status

- Component 3's model development data (`data/raw/Component3_Dataset.csv`) is a **synthetic /
  simulated development dataset**, generated to represent plausible layer-wise smokehouse drying
  behavior. It is **not** physically field-collected sensor data and must never be described as
  such.
- **24,463 rows**, spanning **12 complete drying batches** across **2 smokehouses** (`SH01`,
  `SH02`; 6 batches each), 3 physical layers per batch (`L1`/`L2`/`L3`), sampled at a nominal
  10-minute interval (with 12 genuine 20-minute packet-loss gaps preserved as-is).
- Raw dataset identity: 18 columns, SHA-256
  `5ee06510b578df79311d92492e0aba29354e1b43e304560d927b03b745a5aa1c`, matching the hash recorded
  by the Stage 02 target-validation report.
- `Smokehouse_Volume_m3` is a fixed per-smokehouse value (SH01 = 33.08 m³, SH02 = 39.60 m³)
  derived from **assumed** smokehouse dimensions; the dimensions have **not** been physically
  measured or verified. Because the dataset contains only two smokehouses, the volume column
  carries the same information as `Smokehouse_ID`, so no independent physical volume effect
  and no generalization to other smokehouse sizes can be claimed.
- Feature engineering produces 42 columns; Stage 08 selects 17 raw model inputs
  (`Smokehouse_ID`, `Layer_ID` and 15 numeric features), which become 20 transformed features.
  `Smokehouse_Volume_m3` is the selected size descriptor; `Layer_Area_m2` is not a selected
  model input.

## 2. Evaluation Design

- Splitting is performed at the **complete `Smokehouse_ID + Batch_ID` group level** — individual
  10-minute rows are never treated as independently splittable units. This prevents the same
  physical drying event from leaking across Train/Validation/Test via adjacent rows.
- **Stage 30** evaluates with **5-fold `GroupKFold`** over the 10 development batches (Train +
  Validation combined), refitting preprocessing independently inside every fold and never loading
  the final-test file.
- **Stage 31** evaluates the existing two-batch held-out test partition (`SH01_B03`,
  `SH02_B04`), using preprocessing and model configurations refit on the full Development set
  only, read after fitting was complete. This partition had already been evaluated earlier in
  the research process, so Stage 31 is a **repeat evaluation**, not a first-time blind holdout
  or an independent external validation.
- Across two independent audits, **no confirmed model-training leakage** was found: no test row,
  test label, or test-derived statistic was ever used to fit a preprocessor, model, or
  hyperparameter at any stage (04 through 33 inspected directly at the code level).

## 3. Stage-09 Split Disclosure

The Stage-09 `Smokehouse_ID+Batch_ID` → Train/Validation/Test assignment was **manually
constructed with awareness of the per-batch Fire_Risk_Label distribution**, specifically so that
Training retained adequate representation of the rare Critical class and no split ended up with
zero Warning/Critical examples (a real risk independently reproduced during the Stage-09
robustness audit: a purely positional target-blind rule was shown to be capable of producing an
all-Normal Validation set).

**This is not model-training leakage.** It did not provide the model, the preprocessor, or any
hyperparameter-selection step with access to test data or test labels — that was independently
re-verified at the code level in both audits. What it does mean is that the final-test holdout
cannot be described as a **fully blind** holdout with respect to class distribution: the people
who fixed the split had already seen the full dataset's per-batch Critical/Warning counts,
including those of the two batches that became Test. This reduces the strength of a "completely
blind holdout" claim and is disclosed here transparently rather than left implicit. A structural
analysis (the Stage-09 robustness audit) found that this specific outcome — one Critical-containing
batch landing in the 2-batch test set — is also the single most likely result (~53%) under a
purely random, target-blind group split given that only 7 of 12 batches contain any Critical
example at all; the scarcity of Critical-containing batches is substantially a property of the
dataset, not solely of the manual split choice.

## 4. Critical-Class Limitation

The multiclass classifier (XGBoost XGB_03) showed unstable Critical-class generalization across
unseen batches. Group-based
cross-validation (Stage 30) produced an overall pooled Critical recall of approximately **0.355**,
with fold-level Critical recall varying substantially between held-out batch groups — from **0.0**
(6 Critical rows held out) to **0.90** (30 Critical rows held out) across the 5 folds. On the
held-out test partition (Stage 31, repeat evaluation), all **18 Critical rows** originated from **one** Critical-containing
batch (`SH02_B04`) and were classified as Warning, resulting in a Critical recall of **0.000**.
Because the final Critical cases represent only one independent batch context, this result should
be interpreted as a **high-uncertainty, batch-specific estimate** rather than a universal measure
of Critical-detection capability. The broader, multi-batch Stage-30 evidence — not the single
Stage-31 number — is the primary basis for characterizing this classifier's Critical-class
behavior; Stage 31 is reported as one additional, fragile, corroborating data point.

The separate Ordinal XGBoost Classifier (two binary XGBoost models, `P(Y ≥ Warning)` and
`P(Y ≥ Critical)`, with ordered probability reconstruction and an argmax decision) reaches a
pooled 5-fold GroupKFold Critical recall of **0.4348** and Warning recall of **0.8117** on the
20,405-row development partition. **Neither classifier meets the Critical recall ≥ 0.50
guardrail** (Warning recall ≥ 0.80 is met by both), and neither is eligible for operational
promotion as a Critical-fire alarm.

## 5. Warning Performance

| Metric | Stage 30 (pooled OOF, GroupKFold) | Stage 31 (held-out test, repeat evaluation) |
|---|---:|---:|
| Warning Recall | ≈ 0.8565 | ≈ 0.9861 |

Both figures come from the frozen, unmodified Stage-30/31 result files and were not recomputed or
altered by this repair.

## 6. Regression Performance

Both results are on the synthetic/simulated development data described in §1 and must not be
presented as validated field accuracy.

| Metric | Stage 30 (pooled OOF, GroupKFold) | Stage 31 (held-out test, repeat evaluation) |
|---|---:|---:|
| MAE | 3.1283 h | 3.756103 h |
| RMSE | 3.9558 h | 4.299451 h |
| R² | 0.9860 | 0.983540 |

`Elapsed_Drying_Hours` is a strong predictor in this synthetic target construction (confirmed by
Stage-32 SHAP as the dominant regression feature); the very high R² should be read in that light
rather than as proof of transferable real-world precision.

## 7. External Validation Requirement

A stronger future validation should use **genuinely new unseen batches** — ideally from additional
smokehouse runs not present in this 12-batch dataset — and, where feasible, **real
operational/field/expert-validated observations**. This has **not yet been completed**. Once the
batches in this dataset have been inspected (as they now have been, across two audits and this
repair), any new split drawn from the same 12 batches cannot be described as a completely untouched
holdout (see the Stage-09 robustness audit, Task 5, point 6) — a genuinely blind evaluation
requires data collected and held out before inspection.

## 8. Safety Interpretation

The classifier artifact currently present in the backend
(`backend/app/ml/component_3_smokehouse/fire_risk_pipeline.pkl`, an `OrdinalFireRiskPipeline`) is a
**research/prototype decision-support artifact**. It is **not** a certified standalone fire alarm
and must not be deployed or described as one. That artifact expects the `Layer_Area_m2` input
contract, not the current research contract (`Smokehouse_Volume_m3`), and the current
promotion-readiness gate reports it as **not eligible for operational promotion**
(Critical recall 0.4348 < 0.50). This is consistent with the existing safety language
already present in `component3_inference_contract.json`
(`"safety_limitation": "Critical-class generalization remains limited and batch-sensitive: 2 of 6
Critical-containing development batches produced zero Critical Recall under every method
tested..."`), which this document reaffirms rather than supersedes. The Stage 33 and ordinal
export scripts have been hardened so that they cannot write to the backend.

---

## Provenance

This document synthesizes, without altering any figures, the findings of:
- `component3_full_methodology_audit.md` (first audit — Stages 04–33 code-level review)
- `component3_stage09_split_robustness_audit.md` (second audit — Stage-09 split forensics,
  Critical-holdout reliability, target-blind alternative-split simulation, Stage-30 context)
- The frozen `outputs/reports/30_*`, `31_*`, `32_*`, `33_*` result files (unmodified by this
  repair; see the accompanying change report for hash verification).
