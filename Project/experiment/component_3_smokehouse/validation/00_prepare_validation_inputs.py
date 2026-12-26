"""
Step 0 - build the inputs of the three validation folders from past data.

Leave-one-batch-out backtest: each of the 12 past batches is predicted by
models refitted (in memory, same recipe as the deployed ones) on the other 11
batches, so no batch is ever predicted by a model that saw it. The deployed
models themselves are scored only on the 2 batches they were not fitted on.
"""
import numpy as np
import pandas as pd

import validation_common as c

c.title("STEP 0 - PREPARE VALIDATION INPUTS FROM PAST DATA")
drying, fire, meta = c.load_deployed_models()
features = list(fire.selected_features)
data = pd.read_csv(c.HISTORY_CSV).rename(columns={"Fire_Risk_Assessment_Timestamp": "Assessment"})
data = data.sort_values(["Batch_ID", "Layer_ID", "Timestamp"]).reset_index(drop=True)
data["Total_Drying_Hours"] = data.groupby(c.SEQ)["Remaining_Drying_Time"].transform("max")
batches = sorted(data["Batch_ID"].unique())
print(f"  models: {meta['model_version']} | rows: {len(data)} | batches: {len(batches)}")

# One base row per layer and hourly assessment for the what-if scenarios.
base = data.groupby([*c.SEQ, "Assessment"], sort=False).head(1).copy()
base["Base_ID"] = np.arange(len(base))


def shifted(rows, name):
    """Sustained shift: current level moves, the recent-change features stay."""
    dt, dh = c.SCENARIOS.get(name, (0.0, 0.0))
    new = rows[features].copy()
    new["Temperature_C"] += dt
    new["Humidity_%"] = (new["Humidity_%"] + dh).clip(0, 100)
    return new


names = ["base", *c.SCENARIOS]
all_effects_h = {n: [] for n in c.SCENARIOS}      # every refitted model on every base row
all_effects_r = {n: [] for n in c.SCENARIOS}
parts, scenario_parts = [], []
for batch in batches:
    train, test = data[data["Batch_ID"] != batch], data[data["Batch_ID"] == batch].copy()
    m_dry, m_fire = c.refit(drying, fire, train)
    test["Pred_Remaining"] = m_dry.predict(test[features])
    test[["P_Normal", "P_Warning", "P_Critical"]] = m_fire.predict_proba(test[features])
    # Naive comparator: mean total drying time of the other batches minus elapsed time.
    mean_total = train.groupby(c.SEQ)["Total_Drying_Hours"].first().mean()
    test["Naive_Remaining"] = (mean_total - test["Elapsed_Drying_Hours"]).clip(lower=0)
    parts.append(test)

    hours, risk = {}, {}
    for name in names:
        X = shifted(base, name)
        hours[name] = m_dry.predict(X)
        risk[name] = 1 - m_fire.predict_proba(X)[:, 0]
    own = (base["Batch_ID"] == batch).to_numpy()
    for name in c.SCENARIOS:
        dh, dr = hours[name] - hours["base"], risk[name] - risk["base"]
        all_effects_h[name].append(dh)
        all_effects_r[name].append(dr)
        scenario_parts.append(pd.DataFrame({
            "Base_ID": base["Base_ID"][own], "Scenario": name,
            "Effect_Hours": dh[own], "Effect_Risk": dr[own]}))
    print(f"  {batch}: refitted on 11 other batches, predicted {len(test)} rows")

pred = pd.concat(parts, ignore_index=True)
held = pred["Batch_ID"].isin(c.HELD_OUT_BATCHES)
pred.loc[held, "Deployed_Remaining"] = drying.predict(pred.loc[held, features])
pred.loc[held, "Deployed_Label"] = fire.predict(pred.loc[held, features])
pred["Pred_Label"] = np.array(c.LABELS)[pred[["P_Normal", "P_Warning", "P_Critical"]].to_numpy().argmax(axis=1)]
pred["P_Alert"] = pred["P_Warning"] + pred["P_Critical"]

scen = pd.concat(scenario_parts, ignore_index=True)
stats = []
for name in c.SCENARIOS:
    h, r = np.array(all_effects_h[name]), np.array(all_effects_r[name])
    stats.append(pd.DataFrame({
        "Base_ID": base["Base_ID"].to_numpy(), "Scenario": name,
        "Models_Hours_Mean": h.mean(0), "Models_Hours_SD": h.std(0),
        "Models_Hours_Same_Sign": np.maximum((h > 0).mean(0), (h < 0).mean(0)),
        "Models_Risk_Mean": r.mean(0), "Models_Risk_SD": r.std(0),
        "Models_Risk_Same_Sign": np.maximum((r > 0).mean(0), (r < 0).mean(0))}))
scen = scen.merge(pd.concat(stats), on=["Base_ID", "Scenario"], validate="one_to_one")

ids = ["Timestamp", "Assessment", "Smokehouse_ID", "Batch_ID", "Layer_ID", "Elapsed_Drying_Hours"]
sensors = ["Temperature_C", "Humidity_%"]
drying_cols = ["Remaining_Drying_Time", "Total_Drying_Hours", "Pred_Remaining", "Naive_Remaining", "Deployed_Remaining"]
risk_cols = ["Fire_Risk_Label", "Pred_Label", "P_Alert", "P_Critical", "Deployed_Label"]
trend_in, priority_in, scenario_in = (c.VALIDATION_DIR / f"{n}_validation" / "inputs" for n in ("trend", "priority", "scenario"))
for folder in (trend_in, priority_in, scenario_in):
    folder.mkdir(parents=True, exist_ok=True)
c.save(pred[ids + sensors + drying_cols], trend_in / "historical_drying_predictions.csv")
c.save(pred[ids + sensors + ["Remaining_Drying_Time", "Pred_Remaining", "Naive_Remaining"] + risk_cols],
       priority_in / "historical_risk_predictions.csv")
hourly = pred.groupby([*c.SEQ, "Assessment"], as_index=False).agg(
    Smokehouse_ID=("Smokehouse_ID", "first"), Elapsed_Drying_Hours=("Elapsed_Drying_Hours", "first"),
    Temperature_C=("Temperature_C", "mean"), Humidity=("Humidity_%", "mean"),
    Remaining_Drying_Time=("Remaining_Drying_Time", "first"), Total_Drying_Hours=("Total_Drying_Hours", "first"),
    Pred_Remaining=("Pred_Remaining", "first"), P_Alert=("P_Alert", "mean"), Fire_Risk_Label=("Fire_Risk_Label", "first"))
c.save(hourly, scenario_in / "historical_hourly_states.csv")
c.save(base[["Base_ID"] + ids + sensors + ["Fire_Risk_Label"]], scenario_in / "scenario_base_rows.csv")
c.save(scen, scenario_in / "scenario_predictions.csv")
print("\nInputs ready.")
