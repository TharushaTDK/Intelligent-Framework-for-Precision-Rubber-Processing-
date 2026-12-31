"""
CLASSIFICATION V2 - FINALIZATION PHASE B/C/D
PROMOTION-READINESS GATE FOR ORDINAL XGBOOST CLASSIFIER
============================================================

This script does NOT train or select anything new. It reads the outputs of
01_reproduce_baseline.py and 07_ordinal_severity_classifier.py (rerun on the
current dataset) and reports FOUR separate outcomes:

  A. DATA / ARTIFACT INTEGRITY
     - current dataset SHA-256 hashes (full values), each cross-checked
       against the authoritative data-preparation record that produced it;
     - baseline (XGB_03) reproduces the Stage-30 reference;
     - out-of-fold coverage: every development row exactly once;
     - no batch appears in more than one validation fold;
     - probability reconstruction integrity.
  B. RESEARCH EXECUTION = PASS when every integrity item passes.
  C. CLASSIFICATION PERFORMANCE GUARDRAILS (unchanged requirements):
       Warning Recall  >= 0.80
       Critical Recall >= 0.50
     Comparisons against XGB_03 and against previously recorded ordinal
     values are INFORMATIONAL ONLY: improving on another model is not
     sufficient for operational promotion.
  D. OPERATIONAL_PROMOTION_ELIGIBLE = integrity AND both guardrails AND
     research/backend input-contract compatibility. Even when True, this
     is not deployment authorization; deployment needs a separate,
     explicitly authorized process.

An integrity failure raises (non-zero exit). A failed guardrail does NOT
mean the research execution failed; it blocks operational promotion.

Test split content is never read (its file hash is verified only).
"""

from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


WARNING_GUARDRAIL = 0.80
CRITICAL_GUARDRAIL = 0.50

STAGE30_SUMMARY_PATH = common.REPORT_DIR / \
    "30_group_cross_validation_summary.json"

BACKEND_CONTRACT_PATH = (
    common.ROOT.parents[1] / "backend" /
    "app" / "ml" / "component_3_smokehouse"
    / "component3_inference_contract.json"
)

# Full SHA-256 of the CURRENT dataset files. Each value is also required to
# appear in the authoritative data-preparation record listed with it, so a
# constant cannot be accepted unless the producing stage recorded it.
DATASET_FILES = {
    "raw": (
        common.ROOT / "data" / "raw" / "Component3_Dataset.csv",
        "bc4100608b25e4151ff9c4a0cce40bae32726735f9d509c257b0ad895d352f41",
        common.REPORT_DIR / "02_target_validation_report.txt",
    ),
    "validated": (
        common.ROOT / "data" / "validated" / "Component3_Dataset_Validated.csv",
        "c23a6982f0da74402aa02677c50d07638905b6392ff960e511d9eccd1d14a04e",
        common.REPORT_DIR / "04_preprocessing_report.txt",
    ),
    "preprocessed": (
        common.ROOT / "data" / "processed" / "Component3_Dataset_Preprocessed.csv",
        "4cffa16bb136af7191c1ccae2b2e5e028100ac849a35e47d753213bd376a2e2e",
        common.REPORT_DIR / "05_eda_report.txt",
    ),
    "feature_engineered": (
        common.ROOT / "data" / "processed" / "Component3_Dataset_FeatureEngineered.csv",
        "0268b1e6089ddcf4a040fa82b6aa9e03525af469d1344b1a653d8634d5ac5cd2",
        common.REPORT_DIR / "08_feature_analysis_selection_report.txt",
    ),
    "train": (
        common.TRAIN_PATH,
        "cb0e4a6a06dc749891094ecfcc6b499470a08f2735f2854b37fd560a250b187b",
        common.REPORT_DIR / "09_batch_aware_split_report.txt",
    ),
    "validation": (
        common.VALIDATION_PATH,
        "d39b08e398d81fc49c76e96afa99832dcbd77c0f3d86c59aca7338b03a34bffd",
        common.REPORT_DIR / "09_batch_aware_split_report.txt",
    ),
    "test": (
        common.TEST_PATH,
        "2eeb59fa0337f21c509a4a3842d6f0577ead4c1c3bb6a47846c61bb10d1389b4",
        common.REPORT_DIR / "09_batch_aware_split_report.txt",
    ),
}

# Ordinal development values recorded BEFORE Month / Rain_Level were added
# (informational reference: shows the effect of the external context).
PREVIOUSLY_RECORDED_ORDINAL = {
    "Balanced_Accuracy": 0.7405,
    "Macro_F1": 0.6748,
    "Warning_Recall": 0.8117,
    "Critical_Recall": 0.4348,
    "Critical_Precision": 0.4027,
    "Critical_F2": 0.4280,
}

ORDINAL_KEY_MAP = {
    "Balanced_Accuracy": "Supported_Balanced_Accuracy",
    "Macro_F1": "Supported_Macro_F1",
    "Warning_Recall": "Warning_Recall",
    "Critical_Recall": "Critical_Recall",
    "Critical_Precision": "Critical_Precision",
    "Critical_F2": "Critical_F2",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run():
    print("=" * 78)
    print("PROMOTION-READINESS GATE - ORDINAL XGBOOST CLASSIFIER")
    print("=" * 78)

    rows = []

    def add(group, criterion, result, detail=""):
        rows.append({"Group": group, "Criterion": criterion,
                    "Result": bool(result), "Detail": detail})
        print(f"  [{group:<11}] {'PASS' if result else 'FAIL'}  {criterion}" +
              (f"  ({detail})" if detail else ""))

    # ================= A. INTEGRITY =================
    print("\nA. DATA / ARTIFACT INTEGRITY")

    for name, (path, expected, record_path) in DATASET_FILES.items():
        actual = sha256_file(path)
        record_text = record_path.read_text(
            encoding="utf-8") if record_path.exists() else ""
        recorded = expected in record_text
        add("INTEGRITY", f"Dataset hash current: {name}", actual == expected,
            f"actual={actual}")
        add("INTEGRITY",
            f"Dataset hash recorded by {record_path.name}: {name}", recorded)

    baseline_cmp = pd.read_csv(
        common.OUT_DIR / "01_baseline_reproduction_vs_stage30_reference.csv")
    add("INTEGRITY", f"Baseline {common.BASELINE_TRIAL} reproduces Stage-30 reference",
        bool(baseline_cmp["Match_Within_1e-6"].all()))

    oof = pd.read_csv(common.OUT_DIR / "07_ordinal_argmax_oof_predictions.csv")
    data = common.load_development()
    n_dev = len(data["development"])
    idx = oof["Original_Row_Index"].to_numpy()
    coverage_ok = len(oof) == n_dev and np.array_equal(
        np.sort(idx), np.arange(n_dev))
    add("INTEGRITY", "OOF covers every development row exactly once", coverage_ok,
        f"{len(oof)} OOF rows / {n_dev} development rows")

    labels_ok = np.array_equal(
        oof.sort_values("Original_Row_Index")["y_true_int"].to_numpy(),
        data["development"]["Fire_Risk_Int"].to_numpy(),
    )
    add("INTEGRITY", "OOF true labels align with development labels", labels_ok)

    batches_per_fold = oof.groupby("Batch_ID")["Fold"].nunique()
    add("INTEGRITY", "No batch in more than one validation fold (no batch leakage)",
        bool((batches_per_fold == 1).all()),
        f"{len(batches_per_fold)} batches")

    p = oof[["p_normal", "p_warning", "p_critical"]].to_numpy()
    finite_ok = bool(np.all(np.isfinite(p)))
    range_ok = bool(np.all(p >= -1e-9) and np.all(p <= 1 + 1e-9))
    max_sum_error = float(np.max(np.abs(p.sum(axis=1) - 1.0)))
    argmax_ok = bool(np.all(np.argmax(p, axis=1) ==
                     oof["y_pred_int"].to_numpy()))
    add("INTEGRITY",
        "Probabilities finite and within [0, 1]", finite_ok and range_ok)
    add("INTEGRITY", "Probabilities sum to 1 (tolerance 1e-6)", max_sum_error < 1e-6,
        f"max error {max_sum_error:.2e}")
    add("INTEGRITY", "Stored predictions == argmax(reconstructed probabilities)", argmax_ok)

    integrity_pass = all(r["Result"]
                         for r in rows if r["Group"] == "INTEGRITY")

    # ================= B. RESEARCH EXECUTION =================
    research_execution = "PASS" if integrity_pass else "FAIL"
    print(f"\nB. RESEARCH EXECUTION: {research_execution}")

    # ================= C. PERFORMANCE =================
    with open(common.OUT_DIR / "07_ordinal_argmax_pooled_metrics.json") as f:
        ordinal_pooled = json.load(f)
    warning_recall = float(ordinal_pooled["Warning_Recall"])
    critical_recall = float(ordinal_pooled["Critical_Recall"])

    print("\nC. CLASSIFICATION PERFORMANCE GUARDRAILS (pooled GroupKFold OOF)")
    add("GUARDRAIL", f"Warning Recall >= {WARNING_GUARDRAIL}", warning_recall >= WARNING_GUARDRAIL,
        f"{warning_recall:.4f}")
    add("GUARDRAIL", f"Critical Recall >= {CRITICAL_GUARDRAIL}", critical_recall >= CRITICAL_GUARDRAIL,
        f"{critical_recall:.4f}")
    guardrails_pass = all(r["Result"]
                          for r in rows if r["Group"] == "GUARDRAIL")

    # Informational comparisons (never gating).
    with open(STAGE30_SUMMARY_PATH, encoding="utf-8") as f:
        stage30_cls = json.load(f)["classification"]
    with open(common.OUT_DIR / "01_baseline_reproduction_pooled_summary.json") as f:
        baseline_pooled = json.load(f)
    xgb03 = {
        "Critical_Recall": float(stage30_cls["pooled_oof_critical_recall"]),
        "Macro_F1": float(stage30_cls["pooled_oof_macro_f1"]),
        "Balanced_Accuracy": float(stage30_cls["pooled_oof_balanced_accuracy"]),
        "Critical_F2": float(baseline_pooled.get("Critical_F2", np.nan)),
    }
    print(
        f"\n   Informational (not gating): comparison with multiclass {common.BASELINE_TRIAL} (Stage 30)")
    add("INFO", f"Critical Recall > {common.BASELINE_TRIAL}", critical_recall > xgb03["Critical_Recall"],
        f"{critical_recall:.4f} vs {xgb03['Critical_Recall']:.4f}")
    add("INFO", f"Critical F2 > {common.BASELINE_TRIAL}", ordinal_pooled["Critical_F2"] > xgb03["Critical_F2"],
        f"{ordinal_pooled['Critical_F2']:.4f} vs {xgb03['Critical_F2']:.4f}")
    add("INFO", f"Macro F1 > {common.BASELINE_TRIAL}", ordinal_pooled["Supported_Macro_F1"] > xgb03["Macro_F1"],
        f"{ordinal_pooled['Supported_Macro_F1']:.4f} vs {xgb03['Macro_F1']:.4f}")
    add("INFO", f"Balanced Accuracy > {common.BASELINE_TRIAL}",
        ordinal_pooled["Supported_Balanced_Accuracy"] > xgb03["Balanced_Accuracy"],
        f"{ordinal_pooled['Supported_Balanced_Accuracy']:.4f} vs {xgb03['Balanced_Accuracy']:.4f}")

    repro_rows = []
    for name, key in ORDINAL_KEY_MAP.items():
        current = float(ordinal_pooled[key])
        previous = PREVIOUSLY_RECORDED_ORDINAL[name]
        repro_rows.append({
            "Metric": name, "Previously_Recorded": previous, "Current_Run": current,
            "Abs_Diff": abs(current - previous), "Within_0.0005": abs(current - previous) < 0.0005,
        })
    repro_df = pd.DataFrame(repro_rows)
    add("INFO", "Current ordinal metrics match previously recorded values (+/-0.0005)",
        bool(repro_df["Within_0.0005"].all()))
    repro_df.to_csv(
        common.OUT_DIR / "09_ordinal_reproduction_vs_prior_citation.csv", index=False)

    # ================= D. OPERATIONAL PROMOTION =================
    research_features = pd.read_csv(common.CLS_FEATURE_LIST_PATH)[
        "Feature"].astype(str).tolist()
    with open(BACKEND_CONTRACT_PATH, encoding="utf-8") as f:  # read-only
        backend_features = json.load(f).get(
            "input_contract", {}).get("ordered_features")
    contract_compatible = backend_features == research_features
    research_only = [x for x in research_features if x not in (
        backend_features or [])]
    backend_only = [x for x in (backend_features or [])
                    if x not in research_features]

    print("\nD. OPERATIONAL PROMOTION")
    add("DEPLOYMENT", "Research input contract matches active backend contract", contract_compatible,
        f"research-only {research_only}; backend-only {backend_only}")

    eligible = integrity_pass and guardrails_pass and contract_compatible
    blockers = []
    if not integrity_pass:
        blockers.append("integrity checks failed")
    if warning_recall < WARNING_GUARDRAIL:
        blockers.append(
            f"Warning Recall {warning_recall:.4f} < {WARNING_GUARDRAIL}")
    if critical_recall < CRITICAL_GUARDRAIL:
        blockers.append(
            f"Critical Recall {critical_recall:.4f} < {CRITICAL_GUARDRAIL}")
    if not contract_compatible:
        blockers.append(
            f"input contract mismatch (research-only {research_only}, backend-only {backend_only})")

    rows.append({"Group": "STATUS", "Criterion": "RESEARCH_EXECUTION",
                 "Result": research_execution == "PASS", "Detail": research_execution})
    rows.append({"Group": "STATUS", "Criterion": "OPERATIONAL_PROMOTION_ELIGIBLE",
                 "Result": bool(eligible), "Detail": "; ".join(blockers) or "all requirements met"})

    status_text = ("ELIGIBLE FOR OPERATIONAL PROMOTION (still requires separate deployment authorization)"
                   if eligible else "NOT ELIGIBLE FOR OPERATIONAL PROMOTION")
    print(f"\nRESEARCH_EXECUTION             : {research_execution}")
    print(f"OPERATIONAL_PROMOTION_ELIGIBLE : {eligible}  -> {status_text}")
    for blocker in blockers:
        print(f"  blocker: {blocker}")

    gate_df = pd.DataFrame(
        rows, columns=["Group", "Criterion", "Result", "Detail"])
    gate_df.to_csv(common.OUT_DIR /
                   "09_promotion_readiness_gate.csv", index=False)

    with open(common.OUT_DIR / "09_promotion_readiness_gate_summary.txt", "w", encoding="utf-8") as f:
        f.write("PROMOTION-READINESS GATE - ORDINAL XGBOOST CLASSIFIER\n")
        f.write("=" * 78 + "\n\n")
        for r in rows:
            mark = r["Detail"] if r["Group"] == "STATUS" else (
                "PASS" if r["Result"] else "FAIL")
            f.write(f"[{r['Group']}] {mark:<6} {r['Criterion']}"
                    + (f" ({r['Detail']})" if r["Detail"] and r["Group"] != "STATUS" else "") + "\n")
        f.write(f"\nRESEARCH_EXECUTION: {research_execution}\n")
        f.write(
            f"OPERATIONAL_PROMOTION_ELIGIBLE: {eligible} - {status_text}\n")
        for blocker in blockers:
            f.write(f"  blocker: {blocker}\n")
        f.write(
            "\nNOTES\n"
            "- Guardrails: Warning Recall >= 0.80 and Critical Recall >= 0.50 on pooled "
            "5-fold GroupKFold (Batch_ID) out-of-fold predictions over the 20,405-row "
            "development partition. The reserved test partition was not used.\n"
            f"- Comparisons with {common.BASELINE_TRIAL} and with previously recorded (pre-Month/Rain) values are informational; "
            "improvement over another model is not sufficient for promotion.\n"
            "- Smokehouse_Volume_m3 comes from real, physically verified fields and "
            "duplicates Smokehouse_ID across the two smokehouses; no independent volume effect "
            "or generalization to unseen smokehouse sizes is claimed.\n"
            "- Eligibility is not deployment authorization. 10_final_ordinal_export.py has no "
            "deployment path.\n"
        )

    print(f"\nOutputs saved to: {common.OUT_DIR}")

    if not integrity_pass:
        raise RuntimeError(
            "Promotion gate INTEGRITY FAILURE - research execution FAIL.")

    return {"rows": rows, "research_execution": research_execution, "eligible": eligible}


if __name__ == "__main__":
    run()
