from pathlib import Path
import ast
import hashlib
import json
import os
import platform
import re
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


# ============================================================
# COMPONENT 3 - STAGE 33:
# RESEARCH-ONLY PIPELINE EXPORT (BACKEND DEPLOYMENT DISABLED)
# ============================================================
#
# Purpose:
#   Package the frozen Stage-31 research model behavior as
#   RESEARCH artifacts only, under artifacts/pipelines/.
#
# SAFETY DESIGN (fail closed):
#
#   - This script NEVER writes, copies or replaces anything under
#     the backend directory (models, metadata, inference contract,
#     preprocessing). There is no deployment code path and no
#     override / force option.
#   - A preflight (section 4B) runs BEFORE any data is loaded, any
#     model is fitted or any file is written. Every write target is
#     validated by resolved real path (symlinks/junctions followed),
#     hard-link count and samefile checks; targets must already exist
#     and be on an explicit research allowlist. Any integrity failure
#     raises before a single byte is written.
#   - The research classifier is the MULTICLASS XGBoost trial selected
#     in Stage 29 (multi:softprob, argmax). It is NOT the active backend
#     Ordinal XGBoost pipeline and is never labelled or exported as one.
#   - Operational promotion readiness is evaluated and recorded but
#     never acted upon. Execution checks, accuracy, serialization or
#     reload success do NOT imply promotion eligibility. The Stage-29
#     multiclass trial fails the Critical-recall guardrail (Stage 30 and
#     Stage 31) and is NOT eligible as an operational Critical-fire alarm.
#   - Research/backend input-schema differences (for example
#     Smokehouse_Volume_m3 vs Layer_Area_m2) are detected and
#     reported; columns are never renamed or substituted.
#
# Research artifacts (pre-existing files, overwritten in place):
#
#   artifacts/pipelines/drying_time_pipeline.pkl
#   artifacts/pipelines/fire_risk_pipeline.pkl  (multiclass Stage-29 trial)
#
# Each pipeline includes:
#   - median imputation for numeric features
#   - StandardScaler for numeric features
#   - OneHotEncoder for Smokehouse_ID / Layer_ID
#   - frozen final model
#
# IMPORTANT:
#   Stage-07 temporal/rolling feature construction is NOT inside
#   these sklearn pipelines.
#
#   The backend must construct the frozen 19 selected model input
#   features first (incl. Month and the optional Rain_Level), then
#   pass those features into these pipelines.
#
# Training scope:
#   Train + Validation = Development only.
#
# The Final Test is NOT used for fitting.
# It is used here only for an artifact-integrity check against the
# already-saved Stage-31 predictions. No new model evaluation,
# tuning, threshold adjustment, or model selection occurs.
# ============================================================


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROJECT_ROOT = ROOT.parents[1]

SPLIT_DIR = (
    ROOT / "data" / "splits"
)

REPORT_DIR = (
    ROOT / "outputs" / "reports"
)

REG_FINAL_DIR = (
    ROOT
    / "artifacts"
    / "models"
    / "regression"
    / "final"
)

PIPELINE_ARTIFACT_DIR = (
    ROOT
    / "artifacts"
    / "pipelines"
)

BACKEND_MODEL_DIR = (
    PROJECT_ROOT
    / "backend"
    / "app"
    / "ml"
    / "component_3_smokehouse"
)

# No directories are created by this script. Required directories
# must already exist; this is verified by the section-4B preflight.
# BACKEND_MODEL_DIR is referenced READ-ONLY (protection checks only).

TRAIN_PATH = (
    SPLIT_DIR
    / "Component3_Train.csv"
)

VALIDATION_PATH = (
    SPLIT_DIR
    / "Component3_Validation.csv"
)

TEST_PATH = (
    SPLIT_DIR
    / "Component3_Test.csv"
)

REG_FEATURE_LIST_PATH = (
    REPORT_DIR
    / "08_regression_selected_features.csv"
)

CLS_FEATURE_LIST_PATH = (
    REPORT_DIR
    / "08_classification_selected_features.csv"
)

REG_SELECTION_SUMMARY_PATH = (
    REPORT_DIR
    / "19_final_regression_selection_summary.json"
)

CLS_SELECTION_CONFIG_PATH = (
    REPORT_DIR
    / "29_selected_classification_configuration.csv"
)

REG_SELECTED_ARTIFACT_PATH = (
    REG_FINAL_DIR
    / "selected_regression_model.joblib"
)

STAGE31_SUMMARY_PATH = (
    REPORT_DIR
    / "31_final_test_evaluation_summary.json"
)

STAGE31_REG_PREDICTIONS_PATH = (
    REPORT_DIR
    / "31_regression_final_test_predictions.csv"
)

STAGE31_CLS_PREDICTIONS_PATH = (
    REPORT_DIR
    / "31_classification_final_test_predictions.csv"
)

STAGE32_SUMMARY_PATH = (
    REPORT_DIR
    / "32_shap_explainability_summary.json"
)


# ============================================================
# 2. EXPORT PATHS
# ============================================================

RESEARCH_REG_PIPELINE_PATH = (
    PIPELINE_ARTIFACT_DIR
    / "drying_time_pipeline.pkl"
)

RESEARCH_CLS_PIPELINE_PATH = (
    PIPELINE_ARTIFACT_DIR
    / "fire_risk_pipeline.pkl"
)

# PROTECTED, READ-ONLY backend paths. They are hashed before and
# after execution and rejected as write targets. This script never
# writes to any of them.
BACKEND_REG_PIPELINE_PATH = (
    BACKEND_MODEL_DIR
    / "drying_time_pipeline.pkl"
)

BACKEND_CLS_PIPELINE_PATH = (
    BACKEND_MODEL_DIR
    / "fire_risk_pipeline.pkl"
)

BACKEND_METADATA_PATH = (
    BACKEND_MODEL_DIR
    / "component3_model_metadata.json"
)

BACKEND_CONTRACT_PATH = (
    BACKEND_MODEL_DIR
    / "component3_inference_contract.json"
)

CHECKS_PATH = (
    REPORT_DIR
    / "33_export_final_models_checks.csv"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "33_export_final_models_summary.json"
)

REPORT_PATH = (
    REPORT_DIR
    / "33_export_final_models_report.txt"
)


# ============================================================
# 3. CONSTANTS
# ============================================================

CLASS_ORDER_TEXT = [
    "Normal",
    "Warning",
    "Critical",
]

CLASS_TO_INT = {
    "Normal": 0,
    "Warning": 1,
    "Critical": 2,
}

INT_TO_CLASS = {
    value: key
    for key, value in CLASS_TO_INT.items()
}

MODEL_VERSION = "component3-stage33-v1"


# ============================================================
# 4. HELPERS
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as handle:
        for chunk in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(
                chunk
            )

    return digest.hexdigest()


def make_one_hot_encoder():
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
        )


def make_preprocessor(
    numeric_features,
    categorical_features,
):
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "onehot",
                make_one_hot_encoder(),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def parse_dict_like(value):
    if isinstance(
        value,
        dict,
    ):
        return value

    text = str(
        value
    ).strip()

    if not text:
        return {}

    try:
        parsed = json.loads(
            text
        )

        if isinstance(
            parsed,
            dict,
        ):
            return parsed
    except Exception:
        pass

    try:
        parsed = ast.literal_eval(
            text
        )

        if isinstance(
            parsed,
            dict,
        ):
            return parsed
    except Exception:
        pass

    return {}


def recover_selected_xgb_configuration(
    path,
):
    frame = pd.read_csv(
        path
    )

    if frame.empty:
        raise RuntimeError(
            "Stage-29 selected classification "
            "configuration is empty."
        )

    selected = frame.iloc[
        0
    ]

    family = (
        str(
            selected[
                "Model_Family"
            ]
        )
        if "Model_Family"
        in frame.columns
        else "Unknown"
    )

    trial = (
        str(
            selected[
                "Trial"
            ]
        )
        if "Trial"
        in frame.columns
        else "Unknown"
    )

    params = {}

    for column in [
        "Parameters_JSON",
        "Best_Parameters",
        "Parameters",
        "Params",
    ]:
        if column in frame.columns:
            params = (
                parse_dict_like(
                    selected[
                        column
                    ]
                )
            )

            if params:
                break

    required = [
        "n_estimators",
        "learning_rate",
        "max_depth",
    ]

    missing = [
        parameter
        for parameter in required
        if parameter
        not in params
    ]

    if missing:
        raise RuntimeError(
            "Could not recover exact "
            "Stage-29 XGBoost parameters. "
            f"Missing: {missing}"
        )

    return (
        family,
        trial,
        params,
    )


def normalize_label_column(
    series,
):
    return (
        series
        .astype(str)
        .str.strip()
    )


# ============================================================
# 4B. FAIL-CLOSED EXPORT PREFLIGHT
# ============================================================
#
# Runs BEFORE any data is loaded, any model is fitted and any file
# is written. Everything in this section is read-only.
#
# Two separate outcomes are produced:
#
#   (a) RESEARCH-EXPORT INTEGRITY  - must pass, otherwise the script
#       raises here and nothing is written.
#   (b) OPERATIONAL PROMOTION READINESS - evaluated and recorded only.
#       This script contains no deployment path, so (b) can never
#       cause a backend write, and a PASS of (a) never implies (b).

BACKEND_ROOT = (
    PROJECT_ROOT / "backend"
).resolve()

RESEARCH_ROOT = ROOT.resolve()

RESEARCH_WRITE_DIRS = (
    (RESEARCH_ROOT / "artifacts" / "pipelines").resolve(),
    (RESEARCH_ROOT / "outputs" / "reports").resolve(),
)

# Explicit allowlist: the only files this script may write.
RESEARCH_WRITE_TARGETS = (
    RESEARCH_REG_PIPELINE_PATH,
    RESEARCH_CLS_PIPELINE_PATH,
    CHECKS_PATH,
    SUMMARY_PATH,
    REPORT_PATH,
)

PROTECTED_BACKEND_FILES = (
    BACKEND_REG_PIPELINE_PATH,
    BACKEND_CLS_PIPELINE_PATH,
    BACKEND_METADATA_PATH,
    BACKEND_CONTRACT_PATH,
    BACKEND_MODEL_DIR / "feature_builder.py",
    BACKEND_MODEL_DIR / "model_loader.py",
    BACKEND_MODEL_DIR / "ordinal_fire_risk_pipeline.py",
)

STAGE09_SPLIT_REPORT_PATH = (
    REPORT_DIR / "09_batch_aware_split_report.txt"
)

STAGE10_PREPROCESSOR_METADATA_PATH = (
    ROOT
    / "artifacts"
    / "preprocessing"
    / "component3_feature_preprocessor_metadata.json"
)

STAGE30_SUMMARY_PATH = (
    REPORT_DIR / "30_group_cross_validation_summary.json"
)

EXPECTED_RESEARCH_FEATURES = [
    "Smokehouse_ID",
    "Layer_ID",
    "Temperature_C",
    "Humidity_%",
    "Elapsed_Drying_Hours",
    "Number_of_Sheets",
    "Smokehouse_Volume_m3",
    "Temperature_Rate_per_10min",
    "Humidity_Rate_per_10min",
    "Temperature_Change_30m",
    "Humidity_Change_30m",
    "Temperature_Change_60m",
    "Humidity_Change_60m",
    "Temperature_RollStd_30m",
    "Humidity_RollStd_30m",
    "Temperature_RollStd_60m",
    "Humidity_RollStd_60m",
    "Month",
    "Rain_Level",
]

EXPECTED_TRANSFORMED_FEATURES = [
    "Temperature_C",
    "Humidity_%",
    "Elapsed_Drying_Hours",
    "Number_of_Sheets",
    "Smokehouse_Volume_m3",
    "Temperature_Rate_per_10min",
    "Humidity_Rate_per_10min",
    "Temperature_Change_30m",
    "Humidity_Change_30m",
    "Temperature_Change_60m",
    "Humidity_Change_60m",
    "Temperature_RollStd_30m",
    "Humidity_RollStd_30m",
    "Temperature_RollStd_60m",
    "Humidity_RollStd_60m",
    "Month",
    "Rain_Level",
    "Smokehouse_ID_SH01",
    "Smokehouse_ID_SH02",
    "Layer_ID_L1",
    "Layer_ID_L2",
    "Layer_ID_L3",
]

# Identity of the research classifier built by this script.
# The trial is whatever Stage 29 selected under its fixed policy.
RESEARCH_CLASSIFIER_IDENTITY = {
    "model_family": "XGBoost",
    "trial": str(pd.read_csv(CLS_SELECTION_CONFIG_PATH).iloc[0]["Trial"]),
    "estimator_class": "XGBClassifier",
    "objective": "multi:softprob",
    "classifier_type": "multiclass_argmax",
    "is_ordinal": False,
}

# Class name of the ACTIVE backend classifier. The research
# classifier must never be presented as, or replace, this pipeline.
ACTIVE_BACKEND_CLASSIFIER_CLASS = "OrdinalFireRiskPipeline"

# Stage 19 may select Gradient Boosting or XGBoost (lowest Validation MAE).
REGRESSOR_CLASS_BY_FAMILY = {
    "Gradient_Boosting": GradientBoostingRegressor,
    "XGBoost": XGBRegressor,
}
SUPPORTED_REGRESSORS = tuple(REGRESSOR_CLASS_BY_FAMILY.values())

# Existing project guardrails (unchanged).
WARNING_RECALL_REQUIREMENT = 0.80
CRITICAL_RECALL_REQUIREMENT = 0.50


def _norm(path):
    return os.path.normcase(
        os.path.abspath(str(path))
    )


def _is_within(path, root):
    path_text = _norm(path)
    root_text = _norm(root)
    return (
        path_text == root_text
        or path_text.startswith(
            root_text.rstrip(os.sep) + os.sep
        )
    )


def _path_has_link(path):
    # Reject symlinks / junctions anywhere in the path chain.
    current = Path(os.path.abspath(str(path)))
    for part in [current, *current.parents]:
        if part.is_symlink():
            return True
        is_junction = getattr(part, "is_junction", None)
        if is_junction is not None and is_junction():
            return True
    return False


def resolve_research_write_target(path):
    """
    Return the verified real path of an allowed research write
    target, or raise. Called during preflight for every target and
    again immediately before each write.
    """
    candidate = Path(path)

    if not candidate.is_absolute():
        raise RuntimeError(
            f"Write target is not absolute: {candidate}"
        )

    if not candidate.exists():
        raise RuntimeError(
            "Write target does not already exist; creating new "
            f"files is not permitted: {candidate}"
        )

    if not candidate.is_file():
        raise RuntimeError(
            f"Write target is not a regular file: {candidate}"
        )

    if _path_has_link(candidate):
        raise RuntimeError(
            "Write target path contains a symlink or junction: "
            f"{candidate}"
        )

    real = candidate.resolve(strict=True)

    if _norm(real) != _norm(candidate):
        raise RuntimeError(
            "Write target resolves to a different real path: "
            f"{candidate} -> {real}"
        )

    if _is_within(real, BACKEND_ROOT) or _is_within(
        candidate, BACKEND_ROOT
    ):
        raise RuntimeError(
            "Write target is inside the protected backend "
            f"directory: {real}"
        )

    for protected in PROTECTED_BACKEND_FILES:
        if protected.exists() and os.path.samefile(
            real, protected
        ):
            raise RuntimeError(
                "Write target is the same file as protected "
                f"backend file {protected}"
            )

    if os.stat(real).st_nlink != 1:
        raise RuntimeError(
            "Write target has additional hard links: "
            f"{real}"
        )

    if not any(
        _norm(real.parent) == _norm(allowed_dir)
        for allowed_dir in RESEARCH_WRITE_DIRS
    ):
        raise RuntimeError(
            "Write target is outside the research output "
            f"directories: {real}"
        )

    if _norm(real) not in {
        _norm(Path(target).resolve())
        for target in RESEARCH_WRITE_TARGETS
    }:
        raise RuntimeError(
            "Write target is not on the explicit research "
            f"allowlist: {real}"
        )

    return real


def _read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


print("=" * 78)
print("STAGE 33 PREFLIGHT (read-only, before any load/fit/write)")
print("=" * 78)

integrity_failures = []
preflight_records = []


def _record(group, name, passed, detail=""):
    preflight_records.append(
        {
            "Group": group,
            "Check": name,
            "Status": "PASS" if passed else "FAIL",
            "Detail": detail,
        }
    )
    if group == "INTEGRITY" and not passed:
        integrity_failures.append(f"{name}: {detail}")


# ---- (a1) Output destinations ----------------------------------
for target in RESEARCH_WRITE_TARGETS:
    try:
        resolve_research_write_target(target)
        _record("INTEGRITY", f"Write target allowed: {target.name}", True)
    except Exception as error:
        _record(
            "INTEGRITY",
            f"Write target allowed: {target.name}",
            False,
            str(error),
        )

for directory in (REPORT_DIR, PIPELINE_ARTIFACT_DIR):
    _record(
        "INTEGRITY",
        f"Directory already exists: {directory.name}",
        directory.is_dir(),
        str(directory),
    )

# ---- (a2) Protected backend files: hash snapshot (read-only) ----
PROTECTED_BACKEND_HASHES_BEFORE = {}
for protected in PROTECTED_BACKEND_FILES:
    if protected.exists():
        PROTECTED_BACKEND_HASHES_BEFORE[str(protected)] = (
            sha256_file(protected)
        )
    else:
        PROTECTED_BACKEND_HASHES_BEFORE[str(protected)] = None

# ---- (a3) Current dataset split integrity ----------------------
try:
    stage10_meta = _read_json(STAGE10_PREPROCESSOR_METADATA_PATH)
    split_report_text = STAGE09_SPLIT_REPORT_PATH.read_text(
        encoding="utf-8"
    )
    test_match = re.search(
        r"Test SHA-256:\s*([0-9a-f]{64})",
        split_report_text,
    )
    expected_split_hashes = {
        "train": stage10_meta.get("train_sha256"),
        "validation": stage10_meta.get("validation_sha256"),
        "test": test_match.group(1) if test_match else None,
    }
    for name, path in (
        ("train", TRAIN_PATH),
        ("validation", VALIDATION_PATH),
        ("test", TEST_PATH),
    ):
        expected = expected_split_hashes[name]
        actual = sha256_file(path) if path.exists() else None
        _record(
            "INTEGRITY",
            f"{name} split hash matches recorded current hash",
            expected is not None and actual == expected,
            f"expected={expected} actual={actual}",
        )
except Exception as error:
    _record(
        "INTEGRITY",
        "Split hash records readable",
        False,
        str(error),
    )

# ---- (a4) Research feature contract ----------------------------
try:
    preflight_features = (
        pd.read_csv(REG_FEATURE_LIST_PATH)["Feature"]
        .astype(str)
        .tolist()
    )
    preflight_cls_features = (
        pd.read_csv(CLS_FEATURE_LIST_PATH)["Feature"]
        .astype(str)
        .tolist()
    )
    _record(
        "INTEGRITY",
        "Stage-08 features equal expected research contract",
        preflight_features == EXPECTED_RESEARCH_FEATURES
        and preflight_cls_features == EXPECTED_RESEARCH_FEATURES,
        f"{len(preflight_features)} features",
    )
    _record(
        "INTEGRITY",
        "Smokehouse_Volume_m3 present, Layer_Area_m2 absent",
        "Smokehouse_Volume_m3" in preflight_features
        and "Layer_Area_m2" not in preflight_features,
    )
except Exception as error:
    _record(
        "INTEGRITY",
        "Stage-08 feature lists readable",
        False,
        str(error),
    )

# ---- (a5) Regression artifact identity -------------------------
try:
    stage19_summary = _read_json(REG_SELECTION_SUMMARY_PATH)
    recorded_reg_sha = (
        stage19_summary.get("artifact", {}).get("final_sha256")
    )
    actual_reg_sha = sha256_file(REG_SELECTED_ARTIFACT_PATH)
    _record(
        "INTEGRITY",
        "Selected regression artifact hash matches Stage 19",
        recorded_reg_sha is not None
        and actual_reg_sha == recorded_reg_sha,
        f"sha256={actual_reg_sha}",
    )
    _record(
        "INTEGRITY",
        "Stage 19 selection recorded and matches artifact class",
        stage19_summary.get("selected_model_family")
        in REGRESSOR_CLASS_BY_FAMILY
        and bool(stage19_summary.get("selected_trial_id"))
        and isinstance(
            joblib.load(REG_SELECTED_ARTIFACT_PATH),
            REGRESSOR_CLASS_BY_FAMILY.get(
                stage19_summary.get("selected_model_family"), ()
            ),
        ),
        f"{stage19_summary.get('selected_model_family')} "
        f"{stage19_summary.get('selected_trial_id')}",
    )
except Exception as error:
    _record(
        "INTEGRITY",
        "Stage 19 regression selection readable",
        False,
        str(error),
    )

# ---- (a6) Classification configuration identity ----------------
try:
    preflight_cls_config = pd.read_csv(
        CLS_SELECTION_CONFIG_PATH
    ).iloc[0]
    preflight_cls_params = json.loads(
        preflight_cls_config["Parameters_JSON"]
    )
    _record(
        "INTEGRITY",
        "Stage 29 selection is a multiclass XGBoost trial",
        str(preflight_cls_config["Model_Family"])
        == RESEARCH_CLASSIFIER_IDENTITY["model_family"]
        and str(preflight_cls_config["Trial"])
        == RESEARCH_CLASSIFIER_IDENTITY["trial"]
        and preflight_cls_params.get("objective")
        == RESEARCH_CLASSIFIER_IDENTITY["objective"],
        f"objective={preflight_cls_params.get('objective')}",
    )
except Exception as error:
    _record(
        "INTEGRITY",
        "Stage 29 selection readable",
        False,
        str(error),
    )

# ---- (b) Operational promotion readiness (recorded only) -------
promotion_blockers = []

try:
    backend_contract = _read_json(BACKEND_CONTRACT_PATH)
except Exception as error:
    backend_contract = {}
    promotion_blockers.append(
        f"Backend inference contract unreadable: {error}"
    )

active_classifier_class = (
    backend_contract.get("classification_output", {})
    .get("pipeline_class")
)
backend_ordered_features = (
    backend_contract.get("input_contract", {})
    .get("ordered_features")
)

classifier_identity_compatible = (
    active_classifier_class is not None
    and active_classifier_class
    == RESEARCH_CLASSIFIER_IDENTITY["estimator_class"]
)
if not classifier_identity_compatible:
    promotion_blockers.append(
        "Classifier identity mismatch: research classifier is "
        f"multiclass XGBClassifier {RESEARCH_CLASSIFIER_IDENTITY['trial']}; "
        f"active backend classifier is {active_classifier_class}. "
        f"{RESEARCH_CLASSIFIER_IDENTITY['trial']} must not replace it."
    )

if isinstance(backend_ordered_features, list):
    research_only = [
        f for f in EXPECTED_RESEARCH_FEATURES
        if f not in backend_ordered_features
    ]
    backend_only = [
        f for f in backend_ordered_features
        if f not in EXPECTED_RESEARCH_FEATURES
    ]
    schema_compatible = (
        backend_ordered_features == EXPECTED_RESEARCH_FEATURES
    )
else:
    research_only = list(EXPECTED_RESEARCH_FEATURES)
    backend_only = []
    schema_compatible = False

if not schema_compatible:
    promotion_blockers.append(
        "Input schema mismatch with backend contract: research-only "
        f"features {research_only}; backend-only features "
        f"{backend_only}. Names, order and semantics must agree; "
        "no renaming or substitution is performed."
    )

try:
    stage30_cls = _read_json(STAGE30_SUMMARY_PATH).get(
        "classification", {}
    )
except Exception:
    stage30_cls = {}
try:
    stage31_cls_preflight = _read_json(STAGE31_SUMMARY_PATH).get(
        "classification", {}
    )
except Exception:
    stage31_cls_preflight = {}

GUARDRAIL_EVIDENCE = {
    "stage30_pooled_oof": {
        "Warning_Recall": _as_float(
            stage30_cls.get("pooled_oof_warning_recall")
        ),
        "Critical_Recall": _as_float(
            stage30_cls.get("pooled_oof_critical_recall")
        ),
    },
    "stage31_repeat_test": {
        "Warning_Recall": _as_float(
            stage31_cls_preflight.get("Warning_Recall")
        ),
        "Critical_Recall": _as_float(
            stage31_cls_preflight.get("Critical_Recall")
        ),
    },
}

for source, values in GUARDRAIL_EVIDENCE.items():
    warning_value = values["Warning_Recall"]
    critical_value = values["Critical_Recall"]
    values["Warning_Guardrail_Pass"] = (
        warning_value is not None
        and warning_value >= WARNING_RECALL_REQUIREMENT
    )
    values["Critical_Guardrail_Pass"] = (
        critical_value is not None
        and critical_value >= CRITICAL_RECALL_REQUIREMENT
    )
    if not values["Warning_Guardrail_Pass"]:
        promotion_blockers.append(
            f"{source}: Warning recall {warning_value} < "
            f"{WARNING_RECALL_REQUIREMENT} (or missing)."
        )
    if not values["Critical_Guardrail_Pass"]:
        promotion_blockers.append(
            f"{source}: Critical recall {critical_value} < "
            f"{CRITICAL_RECALL_REQUIREMENT} (or missing)."
        )

# Deployment authorization cannot be granted by this script.
promotion_blockers.append(
    "No deployment authorization: this script has no deployment "
    "path. Any operational promotion requires a separate, explicitly "
    "authorized and validated deployment process."
)

OPERATIONAL_PROMOTION_ELIGIBLE = False  # fixed; see blockers

for blocker in promotion_blockers:
    _record("PROMOTION", "Promotion blocker", False, blocker)

for record in preflight_records:
    print(
        f"[{record['Group']:<9}] {record['Status']:<4} "
        f"{record['Check']}"
        + (f" -- {record['Detail']}" if record["Detail"] else "")
    )

print(
    "\nOperational promotion eligible: "
    f"{OPERATIONAL_PROMOTION_ELIGIBLE} "
    f"({len(promotion_blockers)} blockers)"
)

if integrity_failures:
    raise RuntimeError(
        "Stage 33 preflight FAILED; nothing was written:\n  - "
        + "\n  - ".join(integrity_failures)
    )

print(
    "Research-export integrity preflight: PASS "
    "(research artifacts only; backend writes are impossible)."
)


# ============================================================
# 5. REQUIRED INPUTS
# ============================================================

required_files = [
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    REG_FEATURE_LIST_PATH,
    CLS_FEATURE_LIST_PATH,
    REG_SELECTION_SUMMARY_PATH,
    CLS_SELECTION_CONFIG_PATH,
    REG_SELECTED_ARTIFACT_PATH,
    STAGE31_SUMMARY_PATH,
    STAGE31_REG_PREDICTIONS_PATH,
    STAGE31_CLS_PREDICTIONS_PATH,
    STAGE32_SUMMARY_PATH,
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


# ============================================================
# 6. VERIFY STAGES 31 + 32
# ============================================================

with open(
    STAGE31_SUMMARY_PATH,
    "r",
    encoding="utf-8",
) as handle:
    stage31_summary = json.load(
        handle
    )

with open(
    STAGE32_SUMMARY_PATH,
    "r",
    encoding="utf-8",
) as handle:
    stage32_summary = json.load(
        handle
    )

if (
    stage31_summary.get(
        "methodological_status"
    )
    != "PASS"
):
    raise RuntimeError(
        "Stage 31 methodological "
        "status is not PASS."
    )

if (
    stage31_summary.get(
        "evaluation_scope"
    )
    != "LOCKED_FINAL_TEST"
):
    raise RuntimeError(
        "Stage 31 is not recorded "
        "as locked final-test evaluation."
    )

if (
    stage32_summary.get(
        "methodological_status"
    )
    != "PASS"
):
    raise RuntimeError(
        "Stage 32 methodological "
        "status is not PASS."
    )

stage32_reproduction = (
    stage32_summary.get(
        "stage31_predictions_reproduced",
        {},
    )
)

if not (
    stage32_reproduction.get(
        "regression"
    )
    is True
    and
    stage32_reproduction.get(
        "classification"
    )
    is True
):
    raise RuntimeError(
        "Stage 32 did not verify exact "
        "Stage-31 prediction reproduction."
    )


# ============================================================
# 7. FROZEN FEATURE CONTRACT
# ============================================================

reg_feature_df = pd.read_csv(
    REG_FEATURE_LIST_PATH
)

cls_feature_df = pd.read_csv(
    CLS_FEATURE_LIST_PATH
)

REGRESSION_FEATURES = (
    reg_feature_df[
        "Feature"
    ]
    .astype(str)
    .tolist()
)

CLASSIFICATION_FEATURES = (
    cls_feature_df[
        "Feature"
    ]
    .astype(str)
    .tolist()
)

if (
    REGRESSION_FEATURES
    != CLASSIFICATION_FEATURES
):
    raise RuntimeError(
        "Frozen regression and "
        "classification feature "
        "lists do not match."
    )

SELECTED_FEATURES = (
    REGRESSION_FEATURES
)

if len(
    SELECTED_FEATURES
) != 19:
    raise RuntimeError(
        "Expected 19 selected "
        f"features, found "
        f"{len(SELECTED_FEATURES)}."
    )

CATEGORICAL_FEATURES = [
    "Smokehouse_ID",
    "Layer_ID",
]

NUMERIC_FEATURES = [
    feature
    for feature in (
        SELECTED_FEATURES
    )
    if feature
    not in (
        CATEGORICAL_FEATURES
    )
]

if len(
    NUMERIC_FEATURES
) != 17:
    raise RuntimeError(
        "Expected 17 numeric features, "
        f"found {len(NUMERIC_FEATURES)}."
    )

for forbidden in [
    "Batch_ID",
    "Timestamp",
    "Actual_Total_Drying_Time",
    "Remaining_Drying_Time",
    "Fire_Risk_Label",
]:
    if forbidden in SELECTED_FEATURES:
        raise RuntimeError(
            "Forbidden field found "
            "in exported inference "
            f"feature contract: {forbidden}"
        )


# ============================================================
# 8. RECOVER FROZEN MODEL CONFIGURATIONS
# ============================================================

with open(
    REG_SELECTION_SUMMARY_PATH,
    "r",
    encoding="utf-8",
) as handle:
    regression_selection = (
        json.load(
            handle
        )
    )

selected_reg_family = (
    regression_selection.get(
        "selected_model_family"
    )
)

selected_reg_trial = (
    regression_selection.get(
        "selected_trial_id"
    )
)

selected_reg_artifact = (
    joblib.load(
        REG_SELECTED_ARTIFACT_PATH
    )
)

if not isinstance(
    selected_reg_artifact,
    SUPPORTED_REGRESSORS,
):
    raise RuntimeError(
        "Frozen regression artifact "
        "is not a supported regressor (GradientBoosting / XGBoost)."
    )

(
    selected_cls_family,
    selected_cls_trial,
    xgb_params,
) = (
    recover_selected_xgb_configuration(
        CLS_SELECTION_CONFIG_PATH
    )
)


# ============================================================
# 9. LOAD DEVELOPMENT DATA FOR FINAL EXPORT FIT
# ============================================================

print("=" * 78)
print(
    "COMPONENT 3 - STAGE 33: "
    "EXPORT FINAL INFERENCE PIPELINES"
)
print("=" * 78)

print(
    "\nStage 31: PASS"
)
print(
    "Stage 32: PASS"
)
print(
    "Exporting the frozen "
    "Stage-31 model behavior."
)

train_df = pd.read_csv(
    TRAIN_PATH
)

validation_df = pd.read_csv(
    VALIDATION_PATH
)

development = pd.concat(
    [
        train_df,
        validation_df,
    ],
    ignore_index=True,
)

required_development_columns = (
    SELECTED_FEATURES
    + [
        "Remaining_Drying_Time",
        "Fire_Risk_Label",
    ]
)

missing_dev = [
    column
    for column in (
        required_development_columns
    )
    if column
    not in (
        development.columns
    )
]

if missing_dev:
    raise RuntimeError(
        "Development data missing "
        f"required columns: {missing_dev}"
    )

for feature in (
    NUMERIC_FEATURES
):
    development[
        feature
    ] = pd.to_numeric(
        development[
            feature
        ],
        errors="coerce",
    )

development[
    "Remaining_Drying_Time"
] = pd.to_numeric(
    development[
        "Remaining_Drying_Time"
    ],
    errors="raise",
)

development[
    "Fire_Risk_Label"
] = normalize_label_column(
    development[
        "Fire_Risk_Label"
    ]
)

unexpected_dev_labels = sorted(
    set(
        development[
            "Fire_Risk_Label"
        ].unique()
    )
    - set(
        CLASS_ORDER_TEXT
    )
)

if unexpected_dev_labels:
    raise RuntimeError(
        "Unexpected Development labels: "
        f"{unexpected_dev_labels}"
    )

development[
    "Fire_Risk_Int"
] = (
    development[
        "Fire_Risk_Label"
    ]
    .map(
        CLASS_TO_INT
    )
)

X_development_raw = (
    development[
        SELECTED_FEATURES
    ].copy()
)

y_reg_development = (
    development[
        "Remaining_Drying_Time"
    ]
    .to_numpy(
        dtype=float
    )
)

y_cls_development = (
    development[
        "Fire_Risk_Int"
    ]
    .to_numpy(
        dtype=int
    )
)

development_sample_weights = (
    compute_sample_weight(
        class_weight="balanced",
        y=y_cls_development,
    )
)

print(
    "\nDevelopment rows:",
    f"{len(development):,}",
)
print(
    "Raw inference features:",
    len(
        SELECTED_FEATURES
    ),
)


# ============================================================
# 10. BUILD COMPLETE INFERENCE PIPELINES
# ============================================================

regression_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            make_preprocessor(
                NUMERIC_FEATURES,
                CATEGORICAL_FEATURES,
            ),
        ),
        (
            "model",
            clone(
                selected_reg_artifact
            ),
        ),
    ]
)

classification_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            make_preprocessor(
                NUMERIC_FEATURES,
                CATEGORICAL_FEATURES,
            ),
        ),
        (
            "model",
            XGBClassifier(
                **xgb_params
            ),
        ),
    ]
)

regression_pipeline.fit(
    X_development_raw,
    y_reg_development,
)

classification_pipeline.fit(
    X_development_raw,
    y_cls_development,
    model__sample_weight=(
        development_sample_weights
    ),
)

reg_transformed_names = (
    regression_pipeline[
        "preprocessor"
    ]
    .get_feature_names_out()
    .tolist()
)

cls_transformed_names = (
    classification_pipeline[
        "preprocessor"
    ]
    .get_feature_names_out()
    .tolist()
)

if (
    reg_transformed_names
    != cls_transformed_names
):
    raise RuntimeError(
        "Regression and classification "
        "transformed feature orders differ."
    )

if len(
    reg_transformed_names
) != 22:
    raise RuntimeError(
        "Expected 22 transformed "
        f"features, found "
        f"{len(reg_transformed_names)}."
    )

print(
    "\nPipelines fitted on "
    "Development ONLY."
)
print(
    "Transformed features:",
    len(
        reg_transformed_names
    ),
)


# ============================================================
# 11. CLASSIFIER IDENTITY AND TRANSFORMED CONTRACT (IN MEMORY)
# ============================================================
#
# The fitted research classifier is MULTICLASS XGBoost Stage-29 trial
# (multi:softprob, argmax). It is NOT the active backend Ordinal
# XGBoost pipeline and is never labelled or exported as one.

fitted_reg_model = regression_pipeline.named_steps["model"]
fitted_cls_model = classification_pipeline.named_steps["model"]

identity_errors = []

if not isinstance(fitted_reg_model, SUPPORTED_REGRESSORS):
    identity_errors.append(
        "Research regression model is not a supported regressor."
    )

if (
    type(fitted_cls_model).__name__
    != RESEARCH_CLASSIFIER_IDENTITY["estimator_class"]
):
    identity_errors.append(
        "Research classifier is not XGBClassifier."
    )

if (
    fitted_cls_model.get_params().get("objective")
    != RESEARCH_CLASSIFIER_IDENTITY["objective"]
):
    identity_errors.append(
        "Research classifier objective is not multi:softprob."
    )

if [int(c) for c in getattr(fitted_cls_model, "classes_", [])] != [
    0,
    1,
    2,
]:
    identity_errors.append(
        "Research classifier classes are not [0, 1, 2] "
        "(Normal, Warning, Critical)."
    )

if (
    type(classification_pipeline).__name__
    == ACTIVE_BACKEND_CLASSIFIER_CLASS
    or hasattr(classification_pipeline, "model_o1")
    or hasattr(classification_pipeline, "model_o2")
):
    identity_errors.append(
        "Research classifier presents as the ordinal pipeline."
    )

if selected_cls_trial != RESEARCH_CLASSIFIER_IDENTITY["trial"]:
    identity_errors.append(
        f"Selected classification trial is {selected_cls_trial}, "
        f"not {RESEARCH_CLASSIFIER_IDENTITY['trial']}."
    )

if list(SELECTED_FEATURES) != EXPECTED_RESEARCH_FEATURES:
    identity_errors.append(
        "Selected raw features differ from the research contract."
    )

if reg_transformed_names != EXPECTED_TRANSFORMED_FEATURES:
    identity_errors.append(
        "Transformed feature names/order differ from the research "
        "contract (22 features, Smokehouse_Volume_m3 at position 5, "
        "Month and Rain_Level after the temporal features)."
    )

if identity_errors:
    raise RuntimeError(
        "Model identity / contract check failed; nothing was "
        "written:\n  - " + "\n  - ".join(identity_errors)
    )


# ============================================================
# 12. VERIFY STAGE-31 REPRODUCTION IN MEMORY (BEFORE ANY WRITE)
# ============================================================
#
# The held-out test partition was already evaluated in Stage 31
# (repeat evaluation). Here it is used ONLY to confirm that the
# in-memory pipelines reproduce the saved Stage-31 predictions.
# No metrics, tuning, threshold change or selection occurs.

test_df = pd.read_csv(TEST_PATH)

for feature in NUMERIC_FEATURES:
    test_df[feature] = pd.to_numeric(
        test_df[feature],
        errors="coerce",
    )

X_test_raw = test_df[SELECTED_FEATURES].copy()

stage31_reg_predictions = pd.read_csv(STAGE31_REG_PREDICTIONS_PATH)
stage31_cls_predictions = pd.read_csv(STAGE31_CLS_PREDICTIONS_PATH)

saved_reg_pred = pd.to_numeric(
    stage31_reg_predictions["Predicted_Remaining_Drying_Time"],
    errors="raise",
).to_numpy()

saved_cls_pred = pd.to_numeric(
    stage31_cls_predictions["y_pred_int"],
    errors="raise",
).to_numpy(dtype=int)

inmemory_reg_pred = regression_pipeline.predict(X_test_raw)
inmemory_cls_pred = (
    classification_pipeline.predict(X_test_raw).astype(int)
)

# XGBRegressor predicts in float32: allow float32 round-off (1e-5 h).
reg_prediction_match = bool(
    np.allclose(
        inmemory_reg_pred,
        saved_reg_pred,
        rtol=1e-6,
        atol=1e-5,
    )
)
cls_prediction_match = bool(
    np.array_equal(inmemory_cls_pred, saved_cls_pred)
)

if not (reg_prediction_match and cls_prediction_match):
    raise RuntimeError(
        "In-memory pipelines do not reproduce Stage-31 predictions; "
        "nothing was written."
    )


# ============================================================
# 13. WRITE RESEARCH PIPELINE ARTIFACTS (GUARDED)
# ============================================================
#
# Only the two pre-existing research pipeline files are written.
# Each destination is re-validated immediately before writing.

reg_write_target = resolve_research_write_target(
    RESEARCH_REG_PIPELINE_PATH
)
joblib.dump(regression_pipeline, reg_write_target)

cls_write_target = resolve_research_write_target(
    RESEARCH_CLS_PIPELINE_PATH
)
joblib.dump(classification_pipeline, cls_write_target)

research_reg_hash = sha256_file(reg_write_target)
research_cls_hash = sha256_file(cls_write_target)

reloaded_reg_pipeline = joblib.load(reg_write_target)
reloaded_cls_pipeline = joblib.load(cls_write_target)

research_reg_reload_match = bool(
    np.allclose(
        reloaded_reg_pipeline.predict(X_test_raw),
        saved_reg_pred,
        rtol=1e-6,
        atol=1e-5,
    )
)
research_cls_reload_match = bool(
    np.array_equal(
        reloaded_cls_pipeline.predict(X_test_raw).astype(int),
        saved_cls_pred,
    )
)

print("\n--- STAGE-31 REPRODUCTION (RESEARCH ARTIFACTS ONLY) ---")
print("In-memory regression match      :", reg_prediction_match)
print("In-memory classification match  :", cls_prediction_match)
print("Reloaded regression match       :", research_reg_reload_match)
print("Reloaded classification match   :", research_cls_reload_match)


# ============================================================
# 14. PROTECTED BACKEND FILES MUST BE UNCHANGED
# ============================================================

PROTECTED_BACKEND_HASHES_AFTER = {
    str(protected): (
        sha256_file(protected) if protected.exists() else None
    )
    for protected in PROTECTED_BACKEND_FILES
}

backend_unchanged = (
    PROTECTED_BACKEND_HASHES_AFTER
    == PROTECTED_BACKEND_HASHES_BEFORE
)


# ============================================================
# 15. PERFORMANCE / LIMITATIONS
# ============================================================

stage31_regression = stage31_summary.get("regression", {})
stage31_classification = stage31_summary.get("classification", {})

critical_recall = _as_float(
    stage31_classification.get("Critical_Recall")
)
warning_recall = _as_float(
    stage31_classification.get("Warning_Recall")
)

critical_limitation = (
    critical_recall is None
    or critical_recall < CRITICAL_RECALL_REQUIREMENT
)


# ============================================================
# 16. RESEARCH INFERENCE CONTRACT (RECORDED IN STAGE-33 SUMMARY)
# ============================================================
#
# This describes the RESEARCH artifacts only. It is never written
# to the backend and does not replace the active backend contract.

research_inference_contract = {
    "scope": "RESEARCH_ONLY_NOT_DEPLOYED",
    "ordered_raw_features": list(SELECTED_FEATURES),
    "categorical_features": list(CATEGORICAL_FEATURES),
    "numeric_features": list(NUMERIC_FEATURES),
    "transformed_feature_order": list(reg_transformed_names),
    "preprocessing_inside_pipeline": (
        "Median imputation + StandardScaler (numeric); "
        "OneHotEncoder(handle_unknown='ignore') (categorical); "
        "fitted on Development (Train + Validation) only"
    ),
    "temporal_feature_note": (
        "Stage-07 temporal/rolling features are not built inside "
        "the pipelines and must be constructed before inference."
    ),
    "classification_output": {
        "classifier_identity": RESEARCH_CLASSIFIER_IDENTITY,
        "class_mapping": CLASS_TO_INT,
    },
    "backend_compatibility": {
        "active_backend_classifier_class": active_classifier_class,
        "classifier_identity_compatible": classifier_identity_compatible,
        "schema_compatible": schema_compatible,
        "research_only_features": research_only,
        "backend_only_features": backend_only,
    },
}


# ============================================================
# 17. CHECKS
# ============================================================

def _status(flag):
    return "PASS" if flag else "FAIL"


checks = [
    {
        "Check": "Preflight research-export integrity",
        "Status": _status(not integrity_failures),
    },
    {
        "Check": "Stage 31 methodological status",
        "Status": _status(
            stage31_summary.get("methodological_status") == "PASS"
        ),
    },
    {
        "Check": "Stage 32 methodological status",
        "Status": _status(
            stage32_summary.get("methodological_status") == "PASS"
        ),
    },
    {
        "Check": (
            "Research classifier identity: multiclass "
            f"{RESEARCH_CLASSIFIER_IDENTITY['trial']} (not ordinal)"
        ),
        "Status": _status(not identity_errors),
    },
    {
        "Check": "Transformed contract: 22 features incl. Smokehouse_Volume_m3, Month, Rain_Level",
        "Status": _status(
            reg_transformed_names == EXPECTED_TRANSFORMED_FEATURES
        ),
    },
    {
        "Check": "In-memory pipelines reproduce Stage 31",
        "Status": _status(
            reg_prediction_match and cls_prediction_match
        ),
    },
    {
        "Check": "Reloaded research artifacts reproduce Stage 31",
        "Status": _status(
            research_reg_reload_match and research_cls_reload_match
        ),
    },
    {
        "Check": "Protected backend files unchanged",
        "Status": _status(backend_unchanged),
    },
    {
        "Check": "No backend write path in this script",
        "Status": "PASS",
    },
]

methodological_pass = all(
    check["Status"] == "PASS" for check in checks
)

# Promotion readiness is reported separately and never as PASS here.
checks.append(
    {
        "Check": "Operational promotion eligible (reported separately)",
        "Status": "NOT_ELIGIBLE",
    }
)
checks.append(
    {
        "Check": "Warning recall >= 0.80 (Stage 30 and Stage 31)",
        "Status": "PASS"
        if all(
            v["Warning_Guardrail_Pass"]
            for v in GUARDRAIL_EVIDENCE.values()
        )
        else "FAIL",
    }
)
checks.append(
    {
        "Check": "Critical recall >= 0.50 (Stage 30 and Stage 31)",
        "Status": "PASS"
        if all(
            v["Critical_Guardrail_Pass"]
            for v in GUARDRAIL_EVIDENCE.values()
        )
        else "FAIL",
    }
)

checks_df = pd.DataFrame(checks)

checks_df.to_csv(
    resolve_research_write_target(CHECKS_PATH),
    index=False,
)


# ============================================================
# 18. SUMMARY JSON (RESEARCH ONLY)
# ============================================================

summary = {
    "stage": 33,
    "export_scope": "RESEARCH_ONLY",
    "methodological_status": "PASS" if methodological_pass else "FAIL",
    "deployment_performed": False,
    "backend_files_written": False,
    "backend_files_unchanged": backend_unchanged,
    "operational_promotion_eligible": OPERATIONAL_PROMOTION_ELIGIBLE,
    "operational_promotion_blockers": promotion_blockers,
    "model_version": MODEL_VERSION,
    "development_rows": int(len(X_development_raw)),
    "test_used_for_fit": False,
    "regression": {
        "model_family": selected_reg_family,
        "trial": selected_reg_trial,
        "research_artifact": str(reg_write_target),
        "research_artifact_sha256": research_reg_hash,
        "stage31_repeat_test": stage31_regression,
    },
    "classification": {
        "classifier_identity": RESEARCH_CLASSIFIER_IDENTITY,
        "research_artifact": str(cls_write_target),
        "research_artifact_sha256": research_cls_hash,
        "stage31_repeat_test": stage31_classification,
        "guardrail_evidence": GUARDRAIL_EVIDENCE,
        "critical_detection_limitation": critical_limitation,
        "operational_critical_alarm_eligible": False,
    },
    "research_inference_contract": research_inference_contract,
    "protected_backend_hashes": PROTECTED_BACKEND_HASHES_AFTER,
    "software_environment": {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    },
    "checks": checks,
}

with open(
    resolve_research_write_target(SUMMARY_PATH),
    "w",
    encoding="utf-8",
) as handle:
    json.dump(summary, handle, indent=2)


# ============================================================
# 19. HUMAN-READABLE REPORT (RESEARCH ONLY)
# ============================================================

with open(
    resolve_research_write_target(REPORT_PATH),
    "w",
    encoding="utf-8",
) as report:
    report.write(
        "COMPONENT 3 - STAGE 33: RESEARCH-ONLY PIPELINE EXPORT\n"
    )
    report.write("=" * 78 + "\n\n")
    report.write(
        "SCOPE\n-----\n"
        "Research artifacts only (artifacts/pipelines/). This script "
        "has no backend write path: backend models, metadata and the "
        "inference contract were not written. No deployment was "
        "performed.\n\n"
    )
    report.write("RESEARCH ARTIFACTS\n------------------\n")
    report.write(
        f"Regression ({selected_reg_family} {selected_reg_trial}): "
        f"{reg_write_target}\n  SHA256: {research_reg_hash}\n"
    )
    report.write(
        f"Classification (multiclass XGBoost "
        f"{RESEARCH_CLASSIFIER_IDENTITY['trial']}, NOT ordinal): "
        f"{cls_write_target}\n  SHA256: {research_cls_hash}\n\n"
    )
    report.write("CHECKS\n------\n")
    report.write(checks_df.to_string(index=False) + "\n\n")
    report.write("FIRE-RISK GUARDRAILS (unchanged requirements)\n")
    report.write("---------------------------------------------\n")
    for source, values in GUARDRAIL_EVIDENCE.items():
        warning_text = (
            "PASS" if values["Warning_Guardrail_Pass"] else "FAIL"
        )
        critical_text = (
            "PASS" if values["Critical_Guardrail_Pass"] else "FAIL"
        )
        report.write(
            f"{source}: Warning recall {values['Warning_Recall']} "
            f"({warning_text} vs >= {WARNING_RECALL_REQUIREMENT}); "
            f"Critical recall {values['Critical_Recall']} "
            f"({critical_text} vs >= {CRITICAL_RECALL_REQUIREMENT})\n"
        )
    research_guardrails_pass = all(
        values["Warning_Guardrail_Pass"] and values["Critical_Guardrail_Pass"]
        for values in GUARDRAIL_EVIDENCE.values()
    )
    report.write(
        f"\n{RESEARCH_CLASSIFIER_IDENTITY['trial']} "
        + (
            "meets the recall guardrails in every source above, but "
            "this research multiclass export is still NOT the operational "
            "classifier (the backend uses the ordinal pipeline).\n\n"
            if research_guardrails_pass
            else "is NOT eligible for operational Critical-fire alarm "
            "deployment.\n\n"
        )
    )
    report.write("OPERATIONAL PROMOTION BLOCKERS\n")
    report.write("------------------------------\n")
    for blocker in promotion_blockers:
        report.write(f"- {blocker}\n")
    report.write(
        "\nNOTES\n-----\n"
        "Stage 31 is a repeat evaluation of the existing held-out test "
        "partition. Smokehouse_Volume_m3 comes from assumed, "
        "physically unverified dimensions and duplicates "
        "Smokehouse_ID across the two smokehouses.\n\n"
    )
    report.write("FINAL STATUS\n------------\n")
    report.write(
        "Research export methodological status: "
        f"{'PASS' if methodological_pass else 'FAIL'}\n"
        "Operational promotion: NOT ELIGIBLE (not deployed)\n"
    )


# ============================================================
# 20. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 78)
print(
    "STAGE 33 RESEARCH-ONLY EXPORT: "
    + ("PASS" if methodological_pass else "FAIL")
)
print("=" * 78)
print("Backend files written            : False")
print("Protected backend files unchanged:", backend_unchanged)
print("Operational promotion eligible   : False")
for blocker in promotion_blockers:
    print("  -", blocker)

if not methodological_pass:
    raise RuntimeError(
        "Stage 33 research export checks failed:\n"
        + checks_df.to_string(index=False)
    )
