# Component 3 - Scenario validation summary

Checks met: **14 of 19**

| Check | Value | Criterion | Result | Note |
|---|---|---|---|---|
| Historical support, scenario T-2 | 0.704 | >= 0.8 | NOT MET |  |
| Historical support, scenario T-1 | 0.936 | >= 0.8 | PASS |  |
| Historical support, scenario T+1 | 0.946 | >= 0.8 | PASS |  |
| Historical support, scenario T+2 | 0.712 | >= 0.8 | NOT MET |  |
| Historical support, scenario H-5 | 0.814 | >= 0.8 | PASS |  |
| Historical support, scenario H+5 | 0.779 | >= 0.8 | NOT MET |  |
| Historical support, scenario T+2_H-5 | 0.834 | >= 0.8 | PASS |  |
| Historical support, scenario T-2_H+5 | 0.840 | >= 0.8 | PASS |  |
| Fire risk: humidity response direction | 1.000 | >= 0.6 | PASS | 20 layer/time bands |
| Remaining time: humidity response direction | 1.000 | >= 0.6 | PASS | 29 layer/time bands |
| Fire risk: temperature response direction | 1.000 | >= 0.6 | PASS | 20 layer/time bands |
| Remaining time: temperature response direction | 0.828 | >= 0.6 | PASS | 29 layer/time bands |
| Drying-time effects with >= 80 % model agreement on direction | 0.921 | >= 0.8 | PASS | 27892 non-negligible state/scenario effects |
| Fire-risk effects with >= 80 % model agreement on direction | 0.998 | >= 0.8 | PASS | 10149 non-negligible state/scenario effects |
| Risk change direction after natural temperature moves | 0.970 | >= 0.6 | PASS | 33 changes in 414 events, 8 batches |
| Drying-time direction in matched batch pairs | 0.900 | >= 0.6 | PASS | 50 pairs (not independent); warmer batch really finished earlier in 86% |
| Historical temperature effect keeps its sign without any one batch | 0.667 | >= 0.8 | NOT MET | -0.11 h per °C |
| Actual and predicted controlled effect have the same sign | 0.250 | >= 0.8 | NOT MET | predicted 0.27 h per °C |
| Model what-if (+1 °C) has the sign of the historical effect (1 = yes) | 1.000 | = 1 | PASS | what-if -0.49 h per °C |

## Limits of this evidence

- The past data are the project's synthetic/simulated research dataset, not field measurements. These results do not replace validation in a real smokehouse.
- Only 12 batches from 2 smokehouses (August-September) exist. The 24,463 rows are strongly correlated, so the batch, not the row, is the independent unit.
- Model settings were chosen earlier in the research using 10 of these batches; leave-one-batch-out refitting removes training leakage but not that selection effect.
- The fire-risk output is experimental decision support, not a fire alarm.
- Nobody deliberately changed temperature or humidity in the past data. Scenario results are associations, not proof that changing the heat changes drying time or risk.
- Scenarios are a test of the models; the app does not offer a what-if feature and names no operating targets.
