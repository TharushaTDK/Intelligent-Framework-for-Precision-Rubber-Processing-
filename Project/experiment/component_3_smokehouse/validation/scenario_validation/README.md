# Scenario validation

1. `01_historical_scenario_support_validation.py` - the what-if states exist in other past batches
2. `02_historical_response_consistency_validation.py` - model response direction matches past data
3. `03_scenario_output_robustness_validation.py` - 12 refitted models agree on the response
4. `04_historical_pseudo_intervention_backtest.py` - natural temperature moves and fire risk
5. `05_direction_matched_pseudo_intervention_backtest.py` - warmer against cooler batches at the same hour
6. `06_controlled_temperature_historical_backtest.py` - temperature effect with other factors held constant
7. `07_scenario_validation_final_summary.py` - summary of all checks

This tests the models; the app has no what-if feature. Run instructions, method and limits: `../README.md`.
