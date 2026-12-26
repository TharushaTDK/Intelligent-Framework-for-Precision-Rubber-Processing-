# Priority validation

1. `01_historical_risk_priority_ranking.py` - past Warning/Critical hours are ranked first; recall per class
2. `02_alert_episode_backtest.py` - past risk episodes detected, delay and false alerts
3. `03_layer_priority_validation.py` - riskiest layer and slower-drying layer identified, against simple rules
4. `04_priority_validation_final_summary.py` - summary of all checks

Run instructions, method and limits: `../README.md`.
