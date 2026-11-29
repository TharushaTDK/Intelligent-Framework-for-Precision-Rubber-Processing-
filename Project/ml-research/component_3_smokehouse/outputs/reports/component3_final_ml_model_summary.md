# Component 3 — Final ML Model Summary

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


**This document supplements, and does not replace, `component3_final_methodology_and_limitations.md`.**
It records the end state of the ML development lifecycle after classifier finalization.

## Final Models

**Prediction 1 — Remaining_Drying_Time:**
**Gradient Boosting GB_02** (unchanged throughout this task). Stage-30 development GroupKFold:
MAE 3.1283h, RMSE 3.9558h, R² 0.9860. Stage-31 held-out test (repeat evaluation of a partition
already examined earlier in the research): MAE 3.756103h, RMSE 4.299451h, R² 0.9835396.
Research input contract: 17 raw features including `Smokehouse_Volume_m3` (20 transformed).
Backend artifact: `backend/app/ml/component_3_smokehouse/drying_time_pipeline.pkl`
(SHA-256 `5bc446c3802d3d1d8f4eb997253eee1095410c4ed43edac743990dc8f928fdd6`, unchanged), which
expects the `Layer_Area_m2` input contract and has not been replaced with a model on the current
research contract.

**Prediction 2 — Fire_Risk_Label:**
**Ordinal XGBoost Classifier with Argmax Decision Rule** (the classifier artifact currently in the
backend; **not eligible for operational promotion** under the current promotion-readiness gate
because Critical Recall 0.4348 < 0.50). Development GroupKFold on the current dataset:
Accuracy 0.9661, Balanced Accuracy 0.7405, Macro F1 0.6748, Warning Recall 0.8117,
Critical Recall 0.4348, Critical Precision 0.4027, Critical F1 0.4181, Critical F2 0.4280.
Backend artifact: `backend/app/ml/component_3_smokehouse/fire_risk_pipeline.pkl` (SHA-256
`61b4304b082672e9b7e0f91620e9854cac1abaabefd345a190e375110983083b`), which expects the
`Layer_Area_m2` input contract.

## Why Ordinal XGBoost Was Selected Over XGB_03

**Improved:** Critical Recall (0.3551→0.4348), Critical F2 (0.3684→0.4280), Macro F1
(0.6453→0.6748), Balanced Accuracy (0.7250→0.7405), overall Accuracy (0.9558→0.9661), while
Warning Recall (0.8117) remained above the 0.80 guardrail.

**Cost:** slightly lower Critical Precision (0.4336→0.4027), slightly lower Warning Recall
(0.8565→0.8117), and +25 false Critical alerts (64→89).

**Unresolved:** two of six Critical-containing development batches (`SH02_B01`, `SH02_B02`)
still produce zero Critical Recall — unchanged from XGB_03. This was true under *every* method
tested across two complete experimentation rounds (cost-sensitive weighting, threshold tuning,
two-stage classification, dedicated Critical detector, ordinal classification), strongly
indicating a structural data-scarcity limitation rather than a model-architecture deficiency.

**Dataset is synthetic/simulated.** Independent field validation has not been completed. The
comparison above is based entirely on leakage-safe, development-only, group-aware (Batch_ID)
GroupKFold evidence — never on the Stage-31 held-out test partition, which was already examined
during the XGB_03 research process and cannot be presented as an untouched test.

**Improvement over XGB_03 is not sufficient for operational promotion.** Both classifiers fail
the Critical Recall ≥ 0.50 guardrail (XGB_03: 0.3551 GroupKFold, 0.0000 on the Stage-31 test;
Ordinal: 0.4348 GroupKFold).

## Final ML Lineage

```
Raw (24,463 rows, 18 columns incl. Smokehouse_Volume_m3, SHA 5ee06510b5...)
  |
  v
Validated (24,463 rows, 18 columns, SHA 831d310e3a... - Stage-04 pre-imputation snapshot)
  |
  v
Preprocessed (24,463 rows, SHA ebd4d8f5bf...)
  |
  v
Feature Engineered (24,463 rows, 42 columns, SHA cfa591dd3e...)
  |
  v
Existing Batch-Aware Split (Stage 09, unchanged)
  Train 16,246  |  Validation 4,159  |  Test 4,058 (held out; never used for Ordinal selection)
  |
  v
Development = Train + Validation = 20,405 rows, 10 batches
  |
  +--------------------------------+--------------------------------------------+
  |                                                                              |
  v                                                                              v
REGRESSION BRANCH (frozen)                                    CLASSIFICATION BRANCH
  Stage 11-19: model comparison -> GB_02 selected                Stage 20-29: XGB_03 baseline selected
  Stage 30: GroupKFold validation                                Stage 30: GroupKFold validation (historical)
  Stage 31: held-out test (repeat evaluation)                    Stage 31: held-out test (repeat evaluation)
  Stage 33: hardened, research-only (not run)                     |
  |                                                                v
  v                                                    Controlled improvement research (2 rounds):
Final regression pipeline (UNCHANGED)                    cost-sensitive / threshold / two-stage /
                                                           Critical-vs-Rest detector / ordinal
                                                                  |
                                                                  v
                                                     Ordinal XGBoost Classifier (Argmax)
                                                                  |
                                                                  v
                                                     Promotion-readiness gate:
                                                     RESEARCH_EXECUTION = PASS
                                                     OPERATIONAL_PROMOTION_ELIGIBLE = False
                                                     (Critical Recall 0.4348 < 0.50; input
                                                     contract differs from the backend)
                                                                  |
                                                                  v
                                                     No export: 10_final_ordinal_export.py
                                                     is hardened and performs no writes
```

**Test never appears as a model-selection input for the Ordinal classifier** — it is checked
for SHA-256 integrity only (`888a560220a5555155849d06270829d1612eb7cef01cd8fa533c5a6f61bda417`)
and never loaded into memory by any `classification_v2` script.

## Verification Performed

- All seven dataset hashes (raw, validated, preprocessed, feature-engineered, train, validation,
  test) are verified by the promotion-readiness gate and each is cross-checked against the
  data-preparation report that recorded it (Stages 02, 04, 05, 08, 09).
- Baseline (XGB_03) and Ordinal GroupKFold evidence both re-run on the current dataset; the
  baseline reproduces the Stage-30 reference exactly and the ordinal predictions were
  independently re-derived with 0 mismatches.
- Promotion-readiness gate: integrity checks all PASS (hashes, out-of-fold coverage of all
  20,405 development rows, no batch in more than one fold, probability integrity);
  Warning Recall ≥ 0.80 PASS; **Critical Recall ≥ 0.50 FAIL**; operational promotion NOT eligible.
- Probability integrity: all reconstructed probabilities non-negative, rows sum to 1 within
  1.02e-07, argmax matches stored predictions exactly, 580/20,405 (2.84%) raw monotonicity
  violations corrected deterministically and documented (not hidden).
- Explainability computed separately for O1 and O2 (SHAP, TreeExplainer) — consistent with the
  historical Stage-32 physical story (temperature drives Normal/Warning; humidity variability,
  drying stage, and sheet load drive Critical).

## Remaining Limitations

- Synthetic/simulated dataset — not field-validated.
- `Smokehouse_Volume_m3` (SH01 33.08 m³, SH02 39.60 m³) comes from assumed, physically
  unverified dimensions and duplicates `Smokehouse_ID` across the two smokehouses; no independent
  volume effect or generalization to other smokehouse sizes is claimed.
- Only 6 of 10 development batches (and only 1 of 2 Test batches) contain any
  Critical example; 2 of 6 remain undetectable under every method tried.
- No further modeling experimentation on this same frozen dataset is expected to meaningfully
  change this picture (five distinct architectures tested across two rounds, consistent ceiling).
- This classifier is a **research/prototype decision-support tool**, not a certified fire alarm,
  guaranteed fire detector, or production safety device.

## Status

**ML research on the current dataset is complete.** Regression selected (GB_02). Classification
research complete (XGB_03 and Ordinal XGBoost both evaluated); **neither classifier is eligible
for operational promotion** because both fail the Critical Recall ≥ 0.50 guardrail. No further
model experiments, dataset changes, or threshold/architecture tuning should be performed on this
dataset without a new, separately-scoped research round. The backend still uses the
`Layer_Area_m2` input contract; integrating the current research contract
(`Smokehouse_Volume_m3`) has not been performed and requires verified smokehouse dimensions,
coordinated backend changes and separate, explicit deployment authorization.
