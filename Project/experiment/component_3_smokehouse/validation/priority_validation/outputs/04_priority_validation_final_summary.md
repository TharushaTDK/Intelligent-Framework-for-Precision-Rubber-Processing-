# Component 3 - Priority validation summary

Checks met: **7 of 9**

| Check | Value | Criterion | Result | Note |
|---|---|---|---|---|
| Risk ranking ROC-AUC | 0.996 | >= 0.8 | PASS | 95% batch interval 0.991-0.999; ranking by temperature alone gives 0.959 |
| Warning recall - Refitted model, all 12 batches | 0.859 | >= 0.8 (project guardrail) | PASS |  |
| Critical recall - Refitted model, all 12 batches | 0.583 | >= 0.5 (project guardrail) | PASS |  |
| Warning recall - Deployed model, 2 held-out batches | 0.924 | >= 0.8 (project guardrail) | PASS |  |
| Critical recall - Deployed model, 2 held-out batches | 0.389 | >= 0.5 (project guardrail) | NOT MET |  |
| Past elevated-risk episodes detected | 0.988 | >= 0.8 | PASS | 79/80; median delay 0 min |
| Alert episodes matching a real episode | 0.457 | >= 0.5 | NOT MET | 94 false alerts, 1.6 per batch-day |
| Riskiest layer ranked first | 0.992 | > hottest-layer rule 0.983 | PASS | 119 hours, 7 batches; random = 0.443 |
| Slower-drying layer identified (mean of layer pairs) | 0.898 | >= 0.6 | PASS | 27 layer pairs; chance = 0.5; always 'lower layer first' = 0.963 |

## Limits of this evidence

- The past data are the project's synthetic/simulated research dataset, not field measurements. These results do not replace validation in a real smokehouse.
- Only 12 batches from 2 smokehouses (August-September) exist. The 24,463 rows are strongly correlated, so the batch, not the row, is the independent unit.
- Model settings were chosen earlier in the research using 10 of these batches; leave-one-batch-out refitting removes training leakage but not that selection effect.
- The fire-risk output is experimental decision support, not a fire alarm.
