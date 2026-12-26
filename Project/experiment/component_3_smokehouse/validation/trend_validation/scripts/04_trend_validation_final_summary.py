"""
Trend validation 4 - final summary of scripts 01-03.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.write_summary(OUTPUTS, "04_trend_validation_final_summary",
                ["01_sensor_trend_checks.csv", "02_drying_time_checks.csv", "03_direction_checks.csv"],
                "Component 3 - Trend validation summary", c.COMMON_LIMITS)
