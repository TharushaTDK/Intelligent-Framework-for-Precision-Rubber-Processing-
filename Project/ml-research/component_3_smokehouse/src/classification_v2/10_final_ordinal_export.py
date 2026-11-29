"""
CLASSIFICATION V2 - FINALIZATION PHASE 16/17/22
FINAL ORDINAL XGBOOST EXPORT - DEPLOYMENT DISABLED (FAIL CLOSED)
====================================================================

SAFETY DESIGN

This script previously refit the Ordinal XGBoost Classifier on the full
Development partition and wrote it with joblib.dump() directly over the
ACTIVE backend artifact

  backend/app/ml/component_3_smokehouse/fire_risk_pipeline.pkl

That automatic deployment path has been REMOVED. The script now:

  - performs NO file writes of any kind (no joblib.dump, no CSV/JSON/TXT
    writes, no copies, no renames, no directory creation);
  - never touches backend models, backend metadata or the backend
    inference contract;
  - runs a read-only deployment-readiness preflight and ALWAYS ends by
    raising DeploymentDisabledError. There is no override, force flag or
    alternate destination.

Research validation (07/09) is never treated as approval to deploy. Any
future replacement of the active backend classifier requires a separate,
explicitly authorized deployment process that re-validates model
identity, the input contract, the promotion gate and every artifact hash
before replacing the model, metadata and inference contract together.

The in-memory refit recipe is kept below (fit_final_ordinal_in_memory)
as the frozen methodology reference for that future process; this script
does not call it and never serializes its result.

Does NOT read Component3_Test.csv.
"""

from pathlib import Path
import sys
import json
import hashlib

# Never write bytecode into the backend package or anywhere else.
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

BACKEND_ML_DIR = (
    Path(__file__).resolve().parents[4] / "backend" / "app" / "ml" / "component_3_smokehouse"
)

# PROTECTED, READ-ONLY. Hashed for verification only; never written.
PROTECTED_BACKEND_FILES = {
    "drying_time_pipeline.pkl": BACKEND_ML_DIR / "drying_time_pipeline.pkl",
    "fire_risk_pipeline.pkl": BACKEND_ML_DIR / "fire_risk_pipeline.pkl",
    "component3_model_metadata.json": BACKEND_ML_DIR / "component3_model_metadata.json",
    "component3_inference_contract.json": BACKEND_ML_DIR / "component3_inference_contract.json",
    "feature_builder.py": BACKEND_ML_DIR / "feature_builder.py",
    "model_loader.py": BACKEND_ML_DIR / "model_loader.py",
    "ordinal_fire_risk_pipeline.py": BACKEND_ML_DIR / "ordinal_fire_risk_pipeline.py",
}

# Verified hashes of the ACTIVE backend models, written by the authorized
# Stage-34 deployment (src/34_deploy_backend_models.py). A mismatch means
# the active artifacts changed outside an authorized process: stop.
APPROVED_ACTIVE_BACKEND_HASHES = {
    "drying_time_pipeline.pkl": "a60c8e8a193fc097f2576deced7761e192d8977577c44bef94f68357471abbf1",
    "fire_risk_pipeline.pkl": "7d7f6f945dc5a706e9f8b279c33fd95cd3c48c3b994fcca8b25ecc6ab19fe67d",
}

GATE_CSV_PATH = common.OUT_DIR / "09_promotion_readiness_gate.csv"


class DeploymentDisabledError(RuntimeError):
    """Raised on every run: this script cannot deploy anything."""


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_ordinal_binary_params(base_xgb_params):
    params = dict(base_xgb_params)
    params.pop("num_class", None)
    params["objective"] = "binary:logistic"
    params["eval_metric"] = "logloss"
    return params


def fit_final_ordinal_in_memory(data):
    """
    Frozen refit methodology (identical to 07_ordinal_severity_classifier.py):
    shared preprocessor + O1 (Y>=Warning) + O2 (Y>=Critical), balanced
    weights from the binary targets. Returns in-memory objects only.
    NOT called by this script; never serialized here.
    """
    development = data["development"]
    selected_features = data["selected_features"]
    _, _, xgb_params_multiclass = common.recover_selected_xgb_configuration()
    ordinal_params = make_ordinal_binary_params(xgb_params_multiclass)

    X_raw = development[selected_features].copy()
    y_cls = development["Fire_Risk_Int"].to_numpy(dtype=int)

    preprocessor = common.make_preprocessor(data["numeric_features"], data["categorical_features"])
    preprocessor.fit(X_raw)
    X_transformed = preprocessor.transform(X_raw)

    y_ge_warning = (y_cls >= common.CLASS_TO_INT["Warning"]).astype(int)
    model_o1 = XGBClassifier(**ordinal_params)
    model_o1.fit(X_transformed, y_ge_warning,
                 sample_weight=compute_sample_weight(class_weight="balanced", y=y_ge_warning))

    y_ge_critical = (y_cls >= common.CLASS_TO_INT["Critical"]).astype(int)
    model_o2 = XGBClassifier(**ordinal_params)
    model_o2.fit(X_transformed, y_ge_critical,
                 sample_weight=compute_sample_weight(class_weight="balanced", y=y_ge_critical))

    return preprocessor, model_o1, model_o2


def read_gate_eligibility():
    """Returns (eligible: bool, detail: str) from the 09 gate output.
    Missing/unreadable gate output counts as NOT eligible (fail closed)."""
    import pandas as pd
    if not GATE_CSV_PATH.exists():
        return False, "promotion gate output missing"
    gate = pd.read_csv(GATE_CSV_PATH)
    if "Criterion" not in gate.columns or "Result" not in gate.columns:
        return False, "promotion gate output has unexpected format"
    row = gate[gate["Criterion"] == "OPERATIONAL_PROMOTION_ELIGIBLE"]
    if row.empty:
        return False, "promotion gate does not record OPERATIONAL_PROMOTION_ELIGIBLE"
    value = str(row.iloc[0]["Result"]).strip().lower() == "true"
    return value, f"gate OPERATIONAL_PROMOTION_ELIGIBLE={row.iloc[0]['Result']}"


def run():
    print("=" * 78)
    print("FINAL ORDINAL EXPORT - DEPLOYMENT DISABLED (read-only readiness check)")
    print("=" * 78)

    blockers = []

    # 1. Active backend artifacts must be exactly the approved files.
    print("\n1. Protected backend files (read-only hashes):")
    for name, path in PROTECTED_BACKEND_FILES.items():
        actual = sha256_file(path) if path.exists() else None
        print(f"   {name:<36} {actual}")
        approved = APPROVED_ACTIVE_BACKEND_HASHES.get(name)
        if approved is not None and actual != approved:
            raise RuntimeError(
                f"Active backend artifact {name} hash {actual} differs from the approved "
                f"hash {approved}. STOP - investigate; nothing was written."
            )

    # 2. Promotion gate (research) eligibility.
    eligible, gate_detail = read_gate_eligibility()
    print(f"\n2. Promotion gate: {gate_detail}")
    if not eligible:
        blockers.append(f"Promotion gate: NOT eligible ({gate_detail}).")

    # 3. Input-contract compatibility with the active backend (read-only).
    cls_features = (
        __import__("pandas").read_csv(common.CLS_FEATURE_LIST_PATH)["Feature"].astype(str).tolist()
    )
    contract_path = PROTECTED_BACKEND_FILES["component3_inference_contract.json"]
    with open(contract_path, "r", encoding="utf-8") as handle:
        backend_features = json.load(handle).get("input_contract", {}).get("ordered_features")
    print("\n3. Input contract:")
    print(f"   research (Stage 08): {cls_features}")
    print(f"   backend contract   : {backend_features}")
    if backend_features != cls_features:
        research_only = [f for f in cls_features if f not in (backend_features or [])]
        backend_only = [f for f in (backend_features or []) if f not in cls_features]
        blockers.append(
            "Input contract mismatch with active backend: research-only "
            f"{research_only}, backend-only {backend_only}. No renaming or "
            "substitution is performed."
        )

    # 4. There is no deployment path in this script.
    blockers.append(
        "Deployment disabled in this script: replacing the active backend "
        "classifier requires a separate, explicitly authorized deployment process."
    )

    print("\nDeployment blockers:")
    for blocker in blockers:
        print(f"  - {blocker}")

    raise DeploymentDisabledError(
        "No export performed; nothing was written.\n  - " + "\n  - ".join(blockers)
    )


if __name__ == "__main__":
    run()
