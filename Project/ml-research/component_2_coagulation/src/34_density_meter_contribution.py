"""Step 34: How much the density meter reading improves the coagulation time model."""
from pathlib import Path
import json
import pandas as pd, joblib
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parents[1]
SPLITS=ROOT/"data"/"splits"; MODELS=ROOT/"outputs"/"models"; REP=ROOT/"outputs"/"reports"
BASE=["drc","latex_volume_L","water_amount_L","prepared_1pct_formic_acid_solution_mL"]
SETS={
  "without density meter":BASE,
  "with temperature only":BASE+["latex_temperature_C"],
  "with density meter and temperature":BASE+["diluted_latex_density_g_cm3","latex_temperature_C"],
}
TARGET="coagulation_time_minutes"

def main():
    train=pd.read_csv(SPLITS/"Component2_Train.csv"); test=pd.read_csv(SPLITS/"Component2_Test.csv")
    # same algorithm and settings as the selected model, only the inputs change
    selected=joblib.load(MODELS/"model_2_coagulation_time_best.joblib")
    algo=json.loads((REP/"coagulation_time_selected_model.json").read_text(encoding="utf-8"))["selected_algorithm"]
    rows=[]
    for name,features in SETS.items():
        model=clone(selected).fit(train[features],train[TARGET])
        pred=model.predict(test[features]); y=test[TARGET]
        rows.append({"inputs":name,"features":", ".join(features),"algorithm":algo,
                     "test_MAE_min":mean_absolute_error(y,pred),"test_RMSE_min":mean_squared_error(y,pred)**.5,
                     "test_R2":r2_score(y,pred),"accuracy_pct":100*(1-(abs(y-pred)/y).mean())})
    out=pd.DataFrame(rows); out.to_csv(REP/"34_density_meter_contribution.csv",index=False)
    print(out.to_string(index=False))

if __name__=="__main__": main()
