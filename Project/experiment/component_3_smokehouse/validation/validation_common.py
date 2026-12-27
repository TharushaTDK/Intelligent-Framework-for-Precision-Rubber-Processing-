"""
Component 3 validation - shared helpers.

READ-ONLY towards the rest of the project: past data and deployed models are
only read. Everything is written below this validation folder. The database and
the backend services are not used.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ in the backend folder


matplotlib.use("Agg")

VALIDATION_DIR = Path(__file__).resolve().parent
PROJECT_DIR = VALIDATION_DIR.parents[2]
MODEL_DIR = PROJECT_DIR / "backend" / "app" / "ml" / "component_3_smokehouse"
DATA_DIR = PROJECT_DIR / "ml-research" / "component_3_smokehouse" / "data"
HISTORY_CSV = DATA_DIR / "processed" / "Component3_Dataset_FeatureEngineered.csv"

# Batches the deployed models never saw during fitting (Stage-09 Test split).
HELD_OUT_BATCHES = ("SH01_B03", "SH02_B04")
SEQ = ["Batch_ID", "Layer_ID"]
LABELS = ["Normal", "Warning", "Critical"]
SEED = 42

# Sustained what-if shifts applied to the current reading (temperature in
# deg C, relative humidity in percentage points). They are test perturbations,
# not recommended operating targets.
SCENARIOS = {
    "T-2": (-2.0, 0.0), "T-1": (-1.0, 0.0), "T+1": (1.0, 0.0), "T+2": (2.0, 0.0),
    "H-5": (0.0, -5.0), "H+5": (0.0, 5.0),
    "T+2_H-5": (2.0, -5.0), "T-2_H+5": (-2.0, 5.0),
}

# Pass criteria, fixed BEFORE the first run. Only the two recall guardrails come
# from the project's model contract; the others are validation design choices,
# not published limits. Do not tune them after seeing the results.
CRITERIA = {
    "warning_recall": 0.80,          # component3_inference_contract.json
    "critical_recall": 0.50,         # component3_inference_contract.json
    "sensor_trend_share": 0.80,      # share of layer sequences with expected trend
    "r2": 0.90,
    "trend_direction_6h": 0.90,      # share of 6 h windows predicted as decreasing
    "slope_tolerance": 0.20,         # predicted slope within +/-20 % of actual
    "roc_auc": 0.80,
    "episode_detection": 0.80,
    "alert_precision": 0.50,
    "pairwise_agreement": 0.60,      # chance = 0.50
    "scenario_support": 0.80,
    "direction_agreement": 0.60,     # chance = 0.50
    "robust_sign": 0.80,
}

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def folders(script_file: str) -> tuple[Path, Path, Path]:
    """inputs, outputs, figures of the validation folder a script belongs to."""
    root = Path(script_file).resolve().parents[1]
    paths = tuple(root / name for name in ("inputs", "outputs", "figures"))
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    return paths


def read_input(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(
            f"Missing input: {path}\nRun 00_prepare_validation_inputs.py first (see README.md).")
    frame = pd.read_csv(path)
    for column in ("Timestamp", "Assessment"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column])
    return frame


def read_output(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(
            f"Missing result: {path}\nRun the earlier numbered scripts of this folder first.")
    return pd.read_csv(path)


def save(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.6g")
    print(f"  saved {path.relative_to(VALIDATION_DIR)}")


def title(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def check(name: str, value: float, criterion: str, passed: bool, note: str = "") -> dict:
    """One row of a results table. NaN never passes."""
    ok = bool(passed) and np.isfinite(value)
    print(
        f"  [{'PASS' if ok else 'NOT MET'}] {name}: {value:.3f} (criterion: {criterion}) {note}")
    return {"Check": name, "Value": value, "Criterion": criterion, "Result": "PASS" if ok else "NOT MET", "Note": note}


def write_summary(out_dir: Path, name: str, files: list[str], heading: str, limits: list[str]) -> None:
    title(heading)
    table = pd.concat([read_output(out_dir / f).assign(Source=f)
                      for f in files], ignore_index=True)
    passed = int((table["Result"] == "PASS").sum())
    save(table, out_dir / f"{name}.csv")
    lines = [f"# {heading}", "", f"Checks met: **{passed} of {len(table)}**", "",
             "| Check | Value | Criterion | Result | Note |", "|---|---|---|---|---|"]
    for row in table.itertuples():
        note = "" if pd.isna(row.Note) else row.Note
        lines.append(
            f"| {row.Check} | {row.Value:.3f} | {row.Criterion} | {row.Result} | {note} |")
        print(f"  {row.Result:<8} {row.Check}: {row.Value:.3f} ({row.Criterion})")
    lines += ["", "## Limits of this evidence", ""] + \
        [f"- {item}" for item in limits]
    (out_dir / f"{name}.md").write_text("\n".join(lines) +
                                        "\n", encoding="utf-8")
    print(f"\n  Checks met: {passed} of {len(table)}")
    print(f"  saved {(out_dir / f'{name}.md').relative_to(VALIDATION_DIR)}")


COMMON_LIMITS = [
    "The past data are the project's research dataset, actual field measurements. "
    "These results do not replace validation in a real smokehouse.",
    "Only 12 batches from 2 smokehouses (August-September) exist. The 24,463 rows are strongly "
    "correlated, so the batch, not the row, is the independent unit.",
    "Model settings were chosen earlier in the research using 10 of these batches; leave-one-batch-out "
    "refitting removes training leakage but not that selection effect.",
    "The fire-risk output is experimental decision support, not a fire alarm.",
]


# ------------------------------------------------------------------ statistics

def spearman(a, b) -> float:
    a, b = pd.Series(np.asarray(a)).rank(), pd.Series(np.asarray(b)).rank()
    return float(a.corr(b)) if a.nunique() > 1 and b.nunique() > 1 else np.nan


def batch_bootstrap(frame: pd.DataFrame, statistic, draws: int = 1000) -> tuple[float, float]:
    """95 % interval, resampling whole batches."""
    groups = [g for _, g in frame.groupby("Batch_ID")]
    rng = np.random.default_rng(SEED)
    values = [statistic(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
              for _ in range(draws)]
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


# --------------------------------------------------------------------- figures

def new_figure(heading: str, xlabel: str, ylabel: str, size=(8, 4.5)):
    fig, ax = plt.subplots(figsize=size, facecolor=SURFACE)
    ax.set_title(heading, loc="left", color=INK, fontsize=12, pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    return fig, ax


def save_figure(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"  saved {path.relative_to(VALIDATION_DIR)}")


# ---------------------------------------------------------------------- models

def load_deployed_models():
    """Load both deployed pipelines after checking their recorded SHA-256."""
    import joblib

    sys.path.insert(0, str(MODEL_DIR))
    import ordinal_fire_risk_pipeline  # pyright: ignore[reportMissingImports]  # noqa: F401  (needed to unpickle)

    meta = json.loads(
        (MODEL_DIR / "component3_model_metadata.json").read_text(encoding="utf-8"))
    models = []
    for section, name in (("regression", "drying_time_pipeline.pkl"), ("classification", "fire_risk_pipeline.pkl")):
        path = MODEL_DIR / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta[section]["sha256"]:
            raise SystemExit(
                f"{name} does not match component3_model_metadata.json. Stopped.")
        models.append(joblib.load(path))
    return models[0], models[1], meta


def refit(drying, fire, train: pd.DataFrame):
    """Same recipe and settings as the deployed models, fitted in memory on `train`."""
    from ordinal_fire_risk_pipeline import OrdinalFireRiskPipeline  # pyright: ignore[reportMissingImports]
    from sklearn.base import clone
    from sklearn.utils.class_weight import compute_sample_weight

    features = list(fire.selected_features)
    new_drying = clone(drying).fit(
        train[features], train["Remaining_Drying_Time"])
    pre = clone(fire.preprocessor).fit(train[features])
    X = pre.transform(train[features])
    level = train["Fire_Risk_Label"].map(LABELS.index).to_numpy()
    parts = []
    for estimator, minimum in ((fire.model_o1, 1), (fire.model_o2, 2)):
        y = (level >= minimum).astype(int)
        parts.append(clone(estimator).fit(
            X, y, sample_weight=compute_sample_weight("balanced", y)))
    return new_drying, OrdinalFireRiskPipeline(pre, *parts, features)
