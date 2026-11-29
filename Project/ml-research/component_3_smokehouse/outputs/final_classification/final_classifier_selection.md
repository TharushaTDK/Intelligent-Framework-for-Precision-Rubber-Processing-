# Component 3 — Final Classifier Selection (Promotion Decision)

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


**This document does not rewrite or replace Stage-29's historical selection report
(`outputs/reports/29_classification_final_selection_report.txt`). It records the
subsequent, separate promotion decision made after two rounds of controlled
improvement research.**

## Chronology

1. **Original selection (Stage 29):** XGBoost, trial XGB_03, selected via the Stage-29
   guardrail policy (Warning Recall ≥ 0.80, Critical Recall ≥ 0.50 among candidates,
   highest Macro-F1 among those passing; the Critical guardrail was met on the validation
   partition, Critical Recall 0.6111).
2. **Observed limitation:** Stage-31 held-out test (repeat evaluation) Critical Recall = 0.0
   (0/18 rows, all from one batch, `SH02_B04`, all predicted Warning). Stage-30 development
   GroupKFold showed a broader, batch-sensitive Critical Recall of 0.355, with fold-level values
   ranging 0.0–0.90.
3. **Improvement research, round 1 (classification_v2 experiments):** cost-sensitive weighting, nested probability
   threshold tuning, two-stage (Normal-vs-Abnormal / Warning-vs-Critical) classification. No
   candidate was clearly superior.
4. **Improvement research, round 2 (final):** dedicated Critical-vs-Rest detector combined
   with retrained multiclass logic; ordinal severity classification (cumulative O1/O2 with
   argmax). The Critical-vs-Rest combination achieved the highest raw Critical Recall/F2 of
   any candidate tested but collapsed Warning Recall below the 0.80 guardrail. The Ordinal
   XGBoost Classifier with Argmax Decision Rule was the only candidate, across both rounds, to
   improve Critical Recall, Critical F2, Macro F1, and Balanced Accuracy simultaneously while
   remaining above the Warning guardrail.
5. **Finalization (this task):** both the frozen XGB_03 baseline and the Ordinal candidate
   were independently re-reproduced from the existing classification_v2 harness (exact match
   on all reference metrics). A promotion-readiness gate was evaluated.

## Final Evidence (Development-only, 5-fold GroupKFold by Batch_ID, Test never loaded)

| Metric | XGB_03 (historical baseline) | Ordinal XGBoost Classifier | Change |
|---|---:|---:|---:|
| Accuracy | 0.9558 | 0.9661 | +0.0103 |
| Balanced Accuracy | 0.7250 | 0.7405 | +0.0155 |
| Macro F1 | 0.6453 | 0.6748 | +0.0295 |
| Warning Recall | 0.8565 | 0.8117 | −0.0448 (still ≥ 0.80) |
| Critical Recall | 0.3551 | 0.4348 | +0.0797 |
| Critical Precision | 0.4336 | 0.4027 | −0.0309 |
| Critical F1 | 0.3904 | 0.4181 | +0.0277 |
| Critical F2 | 0.3684 | 0.4280 | +0.0596 |
| False Critical alerts | 64 | 89 | +25 |

Batch-level (6 Critical-containing development batches): **3 improved, 2 unchanged
(both at zero recall before and after), 1 marginally worse** (precision improved on that
batch, partially offsetting the recall dip). No batch was severely regressed — the most
stable batch profile of any candidate tested in either research round.

## Promotion-Readiness Gate — Result: **RESEARCH_EXECUTION PASS; OPERATIONAL PROMOTION NOT ELIGIBLE**

Source: `outputs/classification_v2/09_promotion_readiness_gate.csv` and
`09_promotion_readiness_gate_summary.txt`.

| Group | Criterion | Result |
|---|---|---|
| Integrity | Seven dataset hashes current and recorded by their producing stages (02, 04, 05, 08, 09) | PASS |
| Integrity | Baseline XGB_03 reproduces the Stage-30 reference | PASS (0.00e+00 diff) |
| Integrity | Out-of-fold predictions cover all 20,405 development rows exactly once; labels aligned | PASS |
| Integrity | No batch in more than one validation fold | PASS (10 batches) |
| Integrity | Probability reconstruction integrity | PASS (all P in [0,1]; max\|sum−1\|=1.02e-07; argmax matches stored predictions; 580/20,405 = 2.84% raw monotonicity violations, corrected deterministically, documented) |
| Guardrail | Warning Recall ≥ 0.80 | PASS (0.8117) |
| Guardrail | **Critical Recall ≥ 0.50** | **FAIL (0.4348)** |
| Informational | Critical Recall > XGB_03 | 0.4348 > 0.3551 |
| Informational | Critical F2 > XGB_03 | 0.4280 > 0.3684 |
| Informational | Macro F1 > XGB_03 | 0.6748 > 0.6453 |
| Informational | Balanced Accuracy > XGB_03 | 0.7405 > 0.7250 |
| Deployment | Research input contract matches the active backend contract | FAIL (research uses `Smokehouse_Volume_m3`; backend uses `Layer_Area_m2`) |

Improvement over XGB_03 is reported for information only; it is **not** sufficient for
operational promotion. The gate result is `OPERATIONAL_PROMOTION_ELIGIBLE = False`.

## Final Decision

**NOT ELIGIBLE FOR OPERATIONAL PROMOTION.** The Ordinal XGBoost Classifier with Argmax Decision
Rule is the best-balanced research candidate and is the classifier artifact currently present in
the backend (`backend/app/ml/component_3_smokehouse/fire_risk_pipeline.pkl`, which expects the
`Layer_Area_m2` input contract). It does not meet the Critical Recall ≥ 0.50 guardrail, and no
model built on the current research contract has been exported (`10_final_ordinal_export.py` is
hardened and performs no writes). Any replacement of the backend classifier requires a separate,
explicitly authorized deployment process. XGBoost
XGB_03 is retained as the baseline, archived with a verified byte-identical copy at
`backend/app/ml/component_3_smokehouse/archive/fire_risk_xgb03_baseline_pipeline.pkl` (SHA-256
`8f375f81b16213e5bde09a6f4519e65db2bb872f4b1f076f4565ae4af6a601aa`, matching the pre-promotion
production hash exactly) together with its metadata and inference contract.

This is **not** a claim of proven Critical-class reliability. Two of six Critical-containing
development batches (`SH02_B01`, `SH02_B02`) still produce zero Critical Recall under the Ordinal
classifier, exactly as under every other method tested across two full experimentation rounds.
Its advantage is a measured, development-evidence-based improvement in the overall
classification trade-off — not a resolution of the underlying Critical-class data scarcity (only
6 of 10 development batches contain any Critical example).

The Stage-31 held-out test result for XGB_03 (Warning Recall 0.986, Critical Recall 0.0; a
repeat evaluation of an already-examined partition) remains preserved, unmodified, and is
**not** reused or reinterpreted as an evaluation of the Ordinal classifier. No evaluation of the
Ordinal classifier on the Test split was performed.
