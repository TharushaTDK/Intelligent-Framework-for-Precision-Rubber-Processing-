"""
Priority validation 2 - would past elevated-risk episodes have raised an alert?
An episode is a run of consecutive non-Normal readings in one layer, the same
start/end rule the backend uses for its alert episodes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("PRIORITY 2 - ALERT EPISODE BACKTEST")
d = c.read_input(INPUTS / "historical_risk_predictions.csv").sort_values([*c.SEQ, "Timestamp"])


def episodes(g, column):
    on = g[column] != "Normal"
    run = (on != on.shift()).cumsum()[on]
    return [(e["Timestamp"].iloc[0], e["Timestamp"].iloc[-1], "Critical" if (e[column] == "Critical").any() else "Warning")
            for _, e in g[on].groupby(run)]


actual, alerts = [], []
for (batch, layer), g in d.groupby(c.SEQ):
    real, raised = episodes(g, "Fire_Risk_Label"), episodes(g, "Pred_Label")
    for start, end, level in real:
        hits = [r for r in raised if r[0] <= end and r[1] >= start]
        actual.append({"Batch_ID": batch, "Layer_ID": layer, "Start": start, "End": end, "Peak_Level": level, "Detected": bool(hits),
                       "Delay_Min": max(0, (min(h[0] for h in hits) - start).total_seconds() / 60) if hits else np.nan})
    for start, end, level in raised:
        alerts.append({"Batch_ID": batch, "Layer_ID": layer, "Start": start, "End": end, "Peak_Level": level,
                       "Real_Episode": any(r[0] <= end and r[1] >= start for r in real)})
actual, alerts = pd.DataFrame(actual), pd.DataFrame(alerts)
c.save(actual, OUTPUTS / "02_actual_episodes.csv")
c.save(alerts, OUTPUTS / "02_predicted_alert_episodes.csv")
by_level = actual.groupby("Peak_Level").agg(Episodes=("Detected", "size"), Detected=("Detected", "sum"), Median_Delay_Min=("Delay_Min", "median")).reset_index()
print(by_level.to_string(index=False))
c.save(by_level, OUTPUTS / "02_detection_by_level.csv")
found, precision = actual["Detected"].mean(), alerts["Real_Episode"].mean()
days = d.groupby("Batch_ID")["Elapsed_Drying_Hours"].max().sum() / 24
false_alerts = int((~alerts["Real_Episode"]).sum())
c.save(pd.DataFrame([
    c.check("Past elevated-risk episodes detected", found, f">= {c.CRITERIA['episode_detection']}", found >= c.CRITERIA["episode_detection"],
            f"{int(actual['Detected'].sum())}/{len(actual)}; median delay {actual['Delay_Min'].median():.0f} min"),
    c.check("Alert episodes matching a real episode", precision, f">= {c.CRITERIA['alert_precision']}", precision >= c.CRITERIA["alert_precision"],
            f"{false_alerts} false alerts, {false_alerts / days:.1f} per batch-day"),
]), OUTPUTS / "02_episode_checks.csv")
fig, ax = c.new_figure("Past elevated-risk episodes by peak level", "Peak level of the episode", "Episodes")
x = np.arange(len(by_level))
for shift, values, color, name in ((-0.2, by_level["Episodes"], c.ORANGE, "Actual"), (0.2, by_level["Detected"], c.BLUE, "Detected")):
    ax.bar_label(ax.bar(x + shift, values, 0.37, color=color, label=name), color=c.INK, padding=3)
ax.set_xticks(x, by_level["Peak_Level"])
ax.margins(y=0.15)
ax.legend(frameon=False)
c.save_figure(fig, FIGURES / "02_episode_detection.png")
