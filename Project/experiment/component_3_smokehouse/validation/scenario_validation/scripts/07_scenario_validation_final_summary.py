"""
Scenario validation 7 - final summary of scripts 01-06.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.write_summary(OUTPUTS, "07_scenario_validation_final_summary",
                ["01_support_checks.csv", "02_response_checks.csv", "03_robustness_checks.csv",
                 "04_pseudo_intervention_checks.csv", "05_matched_checks.csv", "06_controlled_checks.csv"],
                "Component 3 - Scenario validation summary",
                c.COMMON_LIMITS + [
                    "Nobody deliberately changed temperature or humidity in the past data. Scenario results are associations, not proof that changing the heat changes drying time or risk.",
                    "Scenarios are a test of the models; the app does not offer a what-if feature and names no operating targets."])
