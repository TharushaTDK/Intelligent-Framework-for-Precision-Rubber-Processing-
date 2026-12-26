# Component 3 - Trend validation summary

Checks met: **7 of 7**

| Check | Value | Criterion | Result | Note |
|---|---|---|---|---|
| Layer sequences with falling humidity | 1.000 | >= 0.8 | PASS | 36 sequences |
| Layer sequences with rising temperature in first 24 h | 1.000 | >= 0.8 | PASS | 36 sequences |
| Drying-time R2, leave-one-batch-out | 0.985 | >= 0.9 | PASS |  |
| Drying-time MAE in hours, leave-one-batch-out | 3.274 | < naive clock 9.37 | PASS | 95% batch interval 2.46-4.31 h; better than clock in 11/12 batches |
| Drying-time MAE in hours, deployed model on held-out batches | 3.826 | < naive clock 11.50 | PASS | 2 batches only |
| 6 h windows with falling predicted time | 0.997 | >= 0.9 | PASS |  |
| Median predicted/actual slope ratio | 0.998 | within 1 +/- 0.2 | PASS | 36/36 sequences within tolerance |

## Limits of this evidence

- The past data are the project's synthetic/simulated research dataset, not field measurements. These results do not replace validation in a real smokehouse.
- Only 12 batches from 2 smokehouses (August-September) exist. The 24,463 rows are strongly correlated, so the batch, not the row, is the independent unit.
- Model settings were chosen earlier in the research using 10 of these batches; leave-one-batch-out refitting removes training leakage but not that selection effect.
- The fire-risk output is experimental decision support, not a fire alarm.
