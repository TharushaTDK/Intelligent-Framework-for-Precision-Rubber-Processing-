"""
Priority validation 4 - final summary of scripts 01-03.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.write_summary(OUTPUTS, "04_priority_validation_final_summary",
                ["01_ranking_checks.csv", "02_episode_checks.csv", "03_layer_priority_checks.csv"],
                "Component 3 - Priority validation summary", c.COMMON_LIMITS)
