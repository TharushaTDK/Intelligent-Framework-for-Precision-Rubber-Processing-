"""
Priority validation 1 - are past Warning/Critical hours ranked above Normal ones?
Unit: one layer in one hourly assessment (the level at which labels were given).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

import validation_common as c

INPUTS, OUTPUTS, FIGURES = c.folders(__file__)
c.title("PRIORITY 1 - RISK RANKING AND CLASS RECALL")
d = c.read_input(INPUTS / "historical_risk_predictions.csv")
a = d.groupby([*c.SEQ, "Assessment"], as_index=False).agg(
    P_Alert=("P_Alert", "mean"), P_Critical=("P_Critical", "mean"), Temperature_C=("Temperature_C", "mean"), Label=("Fire_Risk_Label", "first"))
a["Elevated"] = (a["Label"] != "Normal").astype(int)


def auc(g, column="P_Alert"):
    n1 = g["Elevated"].sum()
    n0 = len(g) - n1
    return (g[column].rank()[g["Elevated"] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


ranked = a.sort_values("P_Alert", ascending=False)
top = []
for share in (0.02, 0.05, 0.10, 0.20):
    k = int(round(len(a) * share))
    hit = ranked.head(k)["Elevated"].sum()
    top.append({"Top_Share": share, "Assessments": k, "Elevated_Found": hit, "Recall": hit / a["Elevated"].sum(),
                "Precision": hit / k, "Lift_vs_Random": hit / k / a["Elevated"].mean()})
top = pd.DataFrame(top)
print(top.round(3).to_string(index=False))
c.save(top, OUTPUTS / "01_top_priority_capture.csv")


def class_table(g, column, scope):
    rows = []
    for label in c.LABELS:
        true, guess = g["Fire_Risk_Label"] == label, g[column] == label
        rows.append({"Scope": scope, "Class": label, "Rows": int(true.sum()), "Predicted": int(guess.sum()),
                     "Recall": (true & guess).sum() / max(true.sum(), 1), "Precision": (true & guess).sum() / max(guess.sum(), 1)})
    return rows


held = d[d["Deployed_Label"].notna()]
classes = pd.DataFrame(class_table(d, "Pred_Label", "Refitted model, all 12 batches")
                       + class_table(held, "Deployed_Label", "Deployed model, 2 held-out batches"))
print(classes.round(3).to_string(index=False))
c.save(classes, OUTPUTS / "01_class_recall.csv")
c.save(pd.crosstab(d["Fire_Risk_Label"], d["Pred_Label"]).reindex(index=c.LABELS, columns=c.LABELS, fill_value=0).reset_index(), OUTPUTS / "01_confusion_matrix.csv")
score, heat = auc(a), auc(a, "Temperature_C")
low, high = c.batch_bootstrap(a, auc, 500)
recall = classes.set_index(["Scope", "Class"])["Recall"]
rows = [c.check("Risk ranking ROC-AUC", score, f">= {c.CRITERIA['roc_auc']}", score >= c.CRITERIA["roc_auc"],
                f"95% batch interval {low:.3f}-{high:.3f}; ranking by temperature alone gives {heat:.3f}")]
for scope in classes["Scope"].unique():
    for label in ("Warning", "Critical"):
        need, value = c.CRITERIA[f"{label.lower()}_recall"], recall[scope, label]
        rows.append(c.check(f"{label} recall - {scope}", value, f">= {need} (project guardrail)", value >= need))
c.save(pd.DataFrame(rows), OUTPUTS / "01_ranking_checks.csv")
fig, ax = c.new_figure("Elevated-risk hours found when the highest-ranked are checked first", "Hours inspected (% of all)", "Elevated-risk hours found (%)")
x = np.arange(1, len(a) + 1) / len(a) * 100
ax.plot(x, ranked["Elevated"].cumsum() / a["Elevated"].sum() * 100, color=c.BLUE, linewidth=2, label="Model priority")
ax.plot([0, 100], [0, 100], color=c.MUTED, linewidth=1.2, linestyle="--", label="Random order")
ax.legend(frameon=False, loc="lower right")
c.save_figure(fig, FIGURES / "01_priority_capture.png")
