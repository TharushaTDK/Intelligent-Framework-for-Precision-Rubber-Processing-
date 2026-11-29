"""
COMPONENT 3 - STAGE 34: AUTHORIZED BACKEND MODEL DEPLOYMENT
=============================================================

The explicitly authorized deployment process that Stage 33 and
classification_v2/10 refer to (both stay read-only / fail closed).

Authorization: the project owner requested on 2026-11-30 that the
models be retrained with the external-context features (Month,
Rain_Level - supervisor recommendation) and that the backend be
updated. The script refuses to run without --authorized-by-owner.

What it deploys (both fitted on Development = Train + Validation only;
Component3_Test.csv is never read here):

  1. drying_time_pipeline.pkl - the Stage-33 research regression
     pipeline (Stage-19 selection), copied byte-for-byte after its hash
     is verified against the Stage-33 summary.
  2. fire_risk_pipeline.pkl   - the Ordinal XGBoost classifier
     (OrdinalFireRiskPipeline), refitted with the frozen recipe
     classification_v2/10.fit_final_ordinal_in_memory (Stage-29
     XGBoost configuration, binarized O1 / O2).

It also writes the backend metadata + inference contract and refreshes
outputs/final_classification/ from the classification_v2 outputs.

Guardrail honesty: the promotion gate's Critical-recall guardrail
(>= 0.50) is NOT met by this classifier, exactly as for the previous
active classifier. This is recorded in the metadata; the classifier
remains an experimental decision-support model, never an alarm.

After running: update the trusted hashes in backend model_loader.py and
classification_v2/10_final_ordinal_export.py, then run
classification_v2/11 (reload test) and 12 (explainability).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
from datetime import date
from pathlib import Path

sys.dont_write_bytecode = True

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
PROJECT_ROOT = ROOT.parents[1]
BACKEND_ML_DIR = PROJECT_ROOT / "backend" / "app" / "ml" / "component_3_smokehouse"
REPORT_DIR = ROOT / "outputs" / "reports"
V2_DIR = ROOT / "outputs" / "classification_v2"
FINAL_DIR = ROOT / "outputs" / "final_classification"

sys.path.insert(0, str(SRC / "classification_v2"))
import common  # noqa: E402

sys.path.insert(0, str(BACKEND_ML_DIR))
import ordinal_fire_risk_pipeline  # noqa: E402  (pickled as this module name)

MODEL_VERSION = "component3-v3-external-context"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_v2_module(filename: str):
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), SRC / "classification_v2" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorized-by-owner", action="store_true")
    if not parser.parse_args().authorized_by_owner:
        raise SystemExit("Refusing to deploy: pass --authorized-by-owner (explicit authorization required).")

    print("=" * 78)
    print("COMPONENT 3 - STAGE 34: AUTHORIZED BACKEND MODEL DEPLOYMENT")
    print("=" * 78)

    # ---------------------------------------------------------------
    # 1. Inputs and their integrity
    # ---------------------------------------------------------------
    stage33 = read_json(REPORT_DIR / "33_export_final_models_summary.json")
    stage19 = read_json(REPORT_DIR / "19_final_regression_selection_summary.json")
    stage30 = read_json(REPORT_DIR / "30_group_cross_validation_summary.json")
    stage31 = read_json(REPORT_DIR / "31_final_test_evaluation_summary.json")
    research_reg_path = ROOT / "artifacts" / "pipelines" / "drying_time_pipeline.pkl"
    if sha256_file(research_reg_path) != stage33["regression"]["research_artifact_sha256"]:
        raise RuntimeError("Research regression pipeline hash differs from the Stage-33 record.")

    cls_features = pd.read_csv(common.CLS_FEATURE_LIST_PATH)["Feature"].astype(str).tolist()
    reg_features = pd.read_csv(REPORT_DIR / "08_regression_selected_features.csv")["Feature"].astype(str).tolist()
    if cls_features != reg_features or len(cls_features) != 19:
        raise RuntimeError("Expected one shared 19-feature contract for both tasks.")

    gate = pd.read_csv(V2_DIR / "09_promotion_readiness_gate.csv")
    gate_results = dict(zip(gate["Criterion"], gate["Result"]))
    execution_ok = str(gate_results.get("RESEARCH_EXECUTION", "")).upper() in {"PASS", "TRUE"}
    integrity_ok = all(
        str(r).upper() == "TRUE" for g, r in zip(gate["Group"], gate["Result"]) if g == "INTEGRITY"
    )
    if not (execution_ok and integrity_ok):
        raise RuntimeError("Promotion gate integrity checks did not pass; nothing deployed.")
    ordinal_pooled = read_json(V2_DIR / "07_ordinal_argmax_pooled_metrics.json")

    # ---------------------------------------------------------------
    # 2. Ordinal classifier: frozen refit recipe (Development only)
    # ---------------------------------------------------------------
    export_module = load_v2_module("10_final_ordinal_export.py")
    data = common.load_development()
    preprocessor, model_o1, model_o2 = export_module.fit_final_ordinal_in_memory(data)
    ordinal = ordinal_fire_risk_pipeline.OrdinalFireRiskPipeline(
        preprocessor, model_o1, model_o2, selected_features=cls_features
    )
    development = data["development"]
    X_dev = development[cls_features].copy()
    proba = ordinal.predict_proba(X_dev)
    pred_int = ordinal.predict_int(X_dev)
    max_sum_error = float(np.max(np.abs(proba.sum(axis=1) - 1.0)))
    if max_sum_error > 1e-6:
        raise RuntimeError("Ordinal probabilities do not sum to 1.")
    in_sample_accuracy = float(np.mean(pred_int == development["Fire_Risk_Int"].to_numpy()))
    raw_violations = int(np.sum(
        model_o2.predict_proba(preprocessor.transform(X_dev))[:, 1]
        > model_o1.predict_proba(preprocessor.transform(X_dev))[:, 1]
    ))

    # ---------------------------------------------------------------
    # 3. Write backend artifacts
    # ---------------------------------------------------------------
    backend_reg = BACKEND_ML_DIR / "drying_time_pipeline.pkl"
    backend_cls = BACKEND_ML_DIR / "fire_risk_pipeline.pkl"
    shutil.copyfile(research_reg_path, backend_reg)
    joblib.dump(ordinal, backend_cls)
    reg_sha = sha256_file(backend_reg)
    cls_sha = sha256_file(backend_cls)

    reloaded = joblib.load(backend_cls)
    reload_diff = float(np.max(np.abs(reloaded.predict_proba(X_dev) - proba)))
    if reload_diff > 1e-6:
        raise RuntimeError("Reloaded ordinal artifact does not reproduce the in-memory model.")
    reg_reloaded = joblib.load(backend_reg)
    transformed_names = [
        str(name).split("__", 1)[-1]
        for name in reg_reloaded.named_steps["preprocessor"].get_feature_names_out()
    ]

    # Reference predictions for classification_v2/11 (reload test).
    reference = pd.DataFrame({
        "Original_Row_Index": np.arange(len(development)),
        "Batch_ID": development["Batch_ID"].to_numpy(),
        "y_true_int": development["Fire_Risk_Int"].to_numpy(),
        "y_pred_label": [common.INT_TO_CLASS[i] for i in pred_int],
        "y_pred_int": pred_int,
        "P_Normal": proba[:, 0],
        "P_Warning": proba[:, 1],
        "P_Critical": proba[:, 2],
    })
    reference.to_csv(FINAL_DIR / "final_ordinal_development_refit_predictions.csv", index=False)

    # Final-classification copies of the current ordinal evidence.
    for source, target in [
        ("07_ordinal_argmax_batch_metrics.csv", "final_ordinal_batch_metrics.csv"),
        ("07_ordinal_argmax_confusion_matrix.csv", "final_ordinal_confusion_matrix.csv"),
        ("07_ordinal_argmax_fold_metrics.csv", "final_ordinal_fold_metrics.csv"),
        ("07_ordinal_argmax_pooled_metrics.json", "final_ordinal_pooled_metrics.json"),
        ("07_ordinal_monotonicity_summary.txt", "final_ordinal_monotonicity_summary.txt"),
        ("08_final_advanced_candidate_comparison.csv", "final_all_candidates_comparison.csv"),
        ("09_promotion_readiness_gate.csv", "final_promotion_readiness_gate.csv"),
        ("09_promotion_readiness_gate_summary.txt", "final_promotion_readiness_gate_summary.txt"),
    ]:
        shutil.copyfile(V2_DIR / source, FINAL_DIR / target)

    # ---------------------------------------------------------------
    # 4. Metadata + inference contract
    # ---------------------------------------------------------------
    numeric = [f for f in cls_features if f not in common.CATEGORICAL_FEATURES]
    old_metadata = read_json(BACKEND_ML_DIR / "component3_model_metadata.json")
    previous = {
        "version": old_metadata.get("model_version"),
        "regression": f"{old_metadata['regression']['model_family']} {old_metadata['regression']['trial']}",
        "classifier": old_metadata["classification"]["model_name"],
        "status": "SUPERSEDED_BY_EXTERNAL_CONTEXT_RETRAIN",
        "superseded_on": str(date.today()),
        "superseded_reason": (
            "Supervisor recommendation: consider external factors. Rain_Condition was added to the "
            "dataset (generated climatological reconstruction, Stage 00) and Month is derived from "
            "Timestamp; every research stage was re-run and both models retrained on 19 features."
        ),
        "feature_contract": old_metadata["feature_contract"]["selected_features"],
        "development_groupkfold_classification": old_metadata["classification"]["development_groupkfold_evidence"],
        "regression_sha256": old_metadata["regression"]["sha256"],
        "classification_sha256": old_metadata["classification"]["sha256"],
    }
    guardrails = {
        "warning_recall_requirement": 0.80,
        "critical_recall_requirement": 0.50,
        "warning_recall": float(ordinal_pooled["Warning_Recall"]),
        "critical_recall": float(ordinal_pooled["Critical_Recall"]),
        "critical_guardrail_met": float(ordinal_pooled["Critical_Recall"]) >= 0.50,
        "note": (
            "The Critical-recall guardrail is NOT met (as for the previous active classifier). "
            "Deployed on the owner's explicit authorization as experimental decision support only."
        ),
    }
    reg_cv = stage30.get("regression", {})
    reg_test = stage31.get("regression", {})
    metadata = {
        "component": old_metadata["component"],
        "model_version": MODEL_VERSION,
        "stage": "34_authorized_backend_deployment",
        "status": "ACTIVE",
        "deployment_authorization": "Project owner request, 2026-11-30: retrain with Month and Rain_Level and update the backend.",
        "promotion_history": [previous] + old_metadata.get("promotion_history", []),
        "training_scope": {
            "fit_data": "Development = Train + Validation (Stage-09 batch-aware split)",
            "development_rows": int(len(development)),
            "development_batches": int(development["Batch_ID"].nunique()),
            "final_test_included_in_fit": False,
        },
        "external_context": {
            "month": "Month of the year (1-12) from the reading timestamp in Sri Lanka local time (UTC+05:30). Training data cover August and September only.",
            "rain_level": "0 = No Rain, 1 = Light Rain, 2 = Moderate Rain, 3 = Heavy Rain. Optional: missing when the user does not enter it; filled by the train-only median imputer (median = 0, No Rain).",
            "rain_data_provenance": "Rain_Condition in the research dataset is a GENERATED climatological reconstruction (src/00_add_rain_condition.py), not a field measurement.",
        },
        "feature_contract": {
            "raw_selected_feature_count": len(cls_features),
            "selected_features": cls_features,
            "numeric_features": numeric,
            "categorical_features": list(common.CATEGORICAL_FEATURES),
            "optional_features": ["Smokehouse_Volume_m3", "Rain_Level"],
            "transformed_feature_count": len(transformed_names),
            "transformed_feature_names": transformed_names,
        },
        "regression": {
            "pipeline": "backend/app/ml/component_3_smokehouse/drying_time_pipeline.pkl",
            "model_family": stage19["selected_model_family"],
            "trial": stage19["selected_trial_id"],
            "model_class": stage19["model_class"],
            "status": "ACTIVE",
            "stage30_development_groupkfold": reg_cv.get("pooled_oof") or reg_cv,
            "stage31_repeat_test": reg_test.get("metrics") or reg_test,
            "sha256": reg_sha,
        },
        "classification": {
            "pipeline": "backend/app/ml/component_3_smokehouse/fire_risk_pipeline.pkl",
            "model_name": "Ordinal XGBoost Classifier with Argmax Decision Rule",
            "status": "ACTIVE_EXPERIMENTAL_CLASSIFIER",
            "base_configuration": f"Stage-29 selection {common.BASELINE_TRIAL} (binarized for O1 / O2)",
            "architecture": old_metadata["classification"]["architecture"],
            "class_mapping": {"0": "Normal", "1": "Warning", "2": "Critical"},
            "development_groupkfold_evidence": {
                "methodology": "5-fold GroupKFold by Batch_ID, Development only, fold-local preprocessing and balanced weights, Test never loaded",
                **{k: ordinal_pooled[k] for k in [
                    "Accuracy", "Supported_Balanced_Accuracy", "Supported_Macro_F1", "Warning_Recall",
                    "Critical_Recall", "Critical_Precision", "Critical_F1", "Critical_F2",
                    "Predicted_Critical_Count", "Actual_Critical_Count",
                ] if k in ordinal_pooled},
            },
            "guardrails": guardrails,
            "raw_monotonicity_violations_development": f"{raw_violations} / {len(development)} rows",
            "critical_detection_limitation": old_metadata["classification"]["critical_detection_limitation"],
            "sha256": cls_sha,
        },
        "research_integrity": {
            **old_metadata["research_integrity"],
            "rain_condition_generated": True,
        },
        "artifact_reproduction": {
            "research_regression_copied_byte_for_byte": True,
            "backend_ordinal_reload_max_abs_probability_difference": reload_diff,
            "max_probability_sum_error": max_sum_error,
            "full_development_in_sample_accuracy": in_sample_accuracy,
        },
        "software_environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "joblib": joblib.__version__,
            "shap": shap.__version__,
        },
    }
    (BACKEND_ML_DIR / "component3_model_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    old_contract = read_json(BACKEND_ML_DIR / "component3_inference_contract.json")
    feature_entries = []
    for name in cls_features:
        entry = {"name": name, "type": "categorical" if name in common.CATEGORICAL_FEATURES else "numeric"}
        entry["required"] = name not in ("Smokehouse_Volume_m3", "Rain_Level")
        feature_entries.append(entry)
    contract = {
        "component": "component_3_smokehouse",
        "model_version": MODEL_VERSION,
        "input_contract": {
            "description": (
                f"The backend must construct these {len(cls_features)} post-feature-engineering inputs "
                "before calling either pipeline. Month and Rain_Level are the external-context inputs."
            ),
            "feature_count": len(cls_features),
            "ordered_features": cls_features,
            "features": feature_entries,
            "categorical_features": list(common.CATEGORICAL_FEATURES),
            "numeric_features": numeric,
            "missing_value_expectations": (
                "Numeric features may be missing: history-dependent features near sequence starts or "
                "gaps, Smokehouse_Volume_m3 when the batch has no measurement, and Rain_Level when the "
                "user does not enter a rain condition. The pipelines' train-only median imputers fill "
                "them. Categorical features must not be missing."
            ),
            "external_context": metadata["external_context"],
            "excluded_runtime_fields": old_contract["input_contract"]["excluded_runtime_fields"],
            "temporal_feature_construction_requirement": old_contract["input_contract"]["temporal_feature_construction_requirement"].replace("7 engineered", "10 temporal"),
        },
        "preprocessing_inside_pipeline": {
            "numeric": "SimpleImputer(strategy='median') + StandardScaler",
            "categorical": "OneHotEncoder(handle_unknown='ignore')",
            "fit_scope": f"Fitted on Development (Train+Validation, {len(development):,} rows) only.",
            "transformed_feature_count": len(transformed_names),
            "transformed_feature_order": transformed_names,
        },
        "regression_output": {
            "pipeline_file": "drying_time_pipeline.pkl",
            "target": "Remaining_Drying_Time",
            "unit": "hours",
            "model_family": stage19["selected_model_family"],
            "selected_trial": stage19["selected_trial_id"],
            "postprocessing_note": old_contract["regression_output"]["postprocessing_note"],
        },
        "classification_output": {
            **{k: v for k, v in old_contract["classification_output"].items()
               if k not in ("development_groupkfold_evidence", "historical_note")},
            "development_groupkfold_evidence": metadata["classification"]["development_groupkfold_evidence"],
            "guardrails": guardrails,
        },
    }
    (BACKEND_ML_DIR / "component3_inference_contract.json").write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")

    manifest = FINAL_DIR / "final_ordinal_export_manifest.txt"
    manifest.write_text(
        "FINAL ORDINAL XGBOOST EXPORT MANIFEST (STAGE 34 AUTHORIZED DEPLOYMENT)\n"
        + "=" * 78 + "\n\n"
        + f"Model version: {MODEL_VERSION}\n"
        + f"Development rows used for final fit: {len(development):,}\n"
        + f"Selected features ({len(cls_features)}): {cls_features}\n"
        + f"Base configuration: {common.BASELINE_TRIAL}\n"
        + f"Active artifact path: {backend_cls}\n"
        + f"Active artifact SHA-256: {cls_sha}\n"
        + f"Drying-time artifact SHA-256: {reg_sha} ({stage19['selected_model_family']} {stage19['selected_trial_id']})\n"
        + f"Max probability sum error: {max_sum_error:.2e}\n"
        + f"Reload max abs probability difference: {reload_diff:.2e}\n"
        + f"Full-Development (in-sample) accuracy: {in_sample_accuracy:.6f}\n"
        + f"Critical-recall guardrail met: {guardrails['critical_guardrail_met']} "
        + f"(pooled OOF {guardrails['critical_recall']:.4f} vs >= 0.50)\n"
        + "Test split NOT used for fitting (never read by this script).\n",
        encoding="utf-8",
    )

    print(f"\nDrying-time pipeline : {reg_sha}  ({stage19['selected_model_family']} {stage19['selected_trial_id']})")
    print(f"Fire-risk pipeline   : {cls_sha}  (ordinal, base {common.BASELINE_TRIAL})")
    print(f"Reload max |dP|      : {reload_diff:.2e}")
    print(f"Transformed features : {len(transformed_names)}")
    print("\nNext: update trusted hashes (model_loader.py, classification_v2/10), run classification_v2/11 and 12.")


if __name__ == "__main__":
    main()
