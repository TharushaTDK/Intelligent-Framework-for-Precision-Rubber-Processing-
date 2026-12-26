"""
Scenario validation 3 - do the 12 leave-one-batch-out models agree on the
direction of each what-if effect? Agreement shows stability, not correctness.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("SCENARIO 3 - ROBUSTNESS ACROSS REFITTED MODELS")
d = c.read_input(INPUTS / "scenario_predictions.csv")
need, rows, checks = c.CRITERIA["robust_sign"], [], []
for name in c.SCENARIOS:
    g = d[d["Scenario"] == name]
    row = {"Scenario": name}
    for key, floor in (("Hours", 0.1), ("Risk", 0.01)):  # ignore practically zero effects
        real = g[g[f"Models_{key}_Mean"].abs() >= floor]
        row |= {f"Mean_Effect_{key}": g[f"Models_{key}_Mean"].mean(), f"Mean_SD_{key}": g[f"Models_{key}_SD"].mean(),
                f"States_With_{key}_Effect": len(real),
                f"{key}_Robust_Share": (real[f"Models_{key}_Same_Sign"] >= 0.8).mean() if len(real) else np.nan}
    rows.append(row)
s = pd.DataFrame(rows)
print(s.round(3).to_string(index=False))
c.save(s, OUTPUTS / "03_robustness_by_scenario.csv")
for key, text in (("Hours", "Drying-time"), ("Risk", "Fire-risk")):
    n = s[f"States_With_{key}_Effect"]
    value = (s[f"{key}_Robust_Share"].fillna(0) * n).sum() / n.sum()
    checks.append(c.check(f"{text} effects with >= 80 % model agreement on direction", value, f">= {need}", value >= need, f"{int(n.sum())} non-negligible state/scenario effects"))
c.save(pd.DataFrame(checks), OUTPUTS / "03_robustness_checks.csv")
for key, color, label, unit in (("Hours", c.BLUE, "remaining drying time", "Mean change (h)"), ("Risk", c.ORANGE, "elevated-risk probability", "Mean change (probability)")):
    fig, ax = c.new_figure(f"What-if effect on {label} (bars: SD across 12 models)", "Scenario (T in °C, H in humidity points)", unit, (9, 4.5))
    ax.bar(s["Scenario"], s[f"Mean_Effect_{key}"], 0.6, color=color, yerr=s[f"Mean_SD_{key}"], ecolor=c.INK, capsize=3)
    ax.axhline(0, color=c.INK, linewidth=1)
    c.save_figure(fig, FIGURES / f"03_scenario_effect_{key.lower()}.png")
