# Component 2 validation - shared helpers, read-only towards the rest of the project.
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True  # no __pycache__ left behind in the backend folder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)

VALIDATION_DIR = Path(__file__).resolve().parent
PROJECT_DIR = VALIDATION_DIR.parents[2]
DATA_DIR = PROJECT_DIR / "ml-research" / "component_2_coagulation" / "data"
TEST_CSV = DATA_DIR / "splits" / "Component2_Test.csv"
HISTORY_CSV = DATA_DIR / "processed" / "latex_coagulation_dataset_final.csv"

# so "import backend...." resolves the same way it does for the real app
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

SEED = 42

# pass criteria, fixed before the first run, not tuned after seeing results
CRITERIA = {
    "water_r2": 0.90,            # model card test R2 = 0.979
    "acid_r2": 0.90,              # model card test R2 = 0.975
    "time_r2": 0.85,               # model card test R2 = 0.934
    "water_mae_L": 0.15,           # model card test MAE = 0.08 L
    "acid_mae_mL": 15.0,           # model card test MAE = 6.41 mL
    "time_mae_min": 20.0,          # model card test MAE = 9.3 min
    "metric_tolerance": 0.10,      # reproduced metric within 10% of the model card value
    "exact_match_share": 1.00,     # deterministic alert/stage/stock logic: every case must match
    "direction_agreement": 0.70,   # share of historical batches agreeing with the what-if slope
}

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


# inputs, outputs, figures of the validation folder a script belongs to
def folders(script_file: str) -> tuple[Path, Path, Path]:
    root = Path(script_file).resolve().parents[1]
    paths = tuple(root / name for name in ("inputs", "outputs", "figures"))
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    return paths


def read_history() -> pd.DataFrame:
    if not HISTORY_CSV.is_file():
        raise SystemExit(f"Missing dataset: {HISTORY_CSV}")
    return pd.read_csv(HISTORY_CSV)


def read_test_split() -> pd.DataFrame:
    if not TEST_CSV.is_file():
        raise SystemExit(f"Missing test split: {TEST_CSV}")
    return pd.read_csv(TEST_CSV)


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


# one row of a results table, NaN never passes
def check(name: str, value: float, criterion: str, passed: bool, note: str = "") -> dict:
    ok = bool(passed) and np.isfinite(value)
    print(f"  [{'PASS' if ok else 'NOT MET'}] {name}: {value:.4f} (criterion: {criterion}) {note}")
    return {"Check": name, "Value": value, "Criterion": criterion,
            "Result": "PASS" if ok else "NOT MET", "Note": note}


def write_summary(out_dir: Path, name: str, files: list[str], heading: str, limits: list[str]) -> None:
    title(heading)
    table = pd.concat([read_output(out_dir / f).assign(Source=f) for f in files], ignore_index=True)
    passed = int((table["Result"] == "PASS").sum())
    save(table, out_dir / f"{name}.csv")
    lines = [f"# {heading}", "", f"Checks met: **{passed} of {len(table)}**", "",
             "| Check | Value | Criterion | Result | Note |", "|---|---|---|---|---|"]
    for row in table.itertuples():
        note = "" if pd.isna(row.Note) else row.Note
        lines.append(f"| {row.Check} | {row.Value:.4f} | {row.Criterion} | {row.Result} | {note} |")
        print(f"  {row.Result:<8} {row.Check}: {row.Value:.4f} ({row.Criterion})")
    lines += ["", "## Limits of this evidence", ""] + [f"- {item}" for item in limits]
    (out_dir / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n  Checks met: {passed} of {len(table)}")
    print(f"  saved {(out_dir / f'{name}.md').relative_to(VALIDATION_DIR)}")


COMMON_LIMITS = [
    "The past data is the project's own research dataset, not measurements collected from a working "
    "rubber estate.",
    "Only 2,476 batches exist, one row per batch; there is no repeated-measures structure to hold "
    "out by group, so the project's own train/validation/test split is used as given.",
    "The deployed models are frozen artifacts (see component2_model_metadata.json); this suite only "
    "reads them, it does not refit or tune anything.",
    "Coagulation time outputs are decision support for the farmer, not a replacement for checking "
    "that the coagulum is actually firm before sheeting.",
]


# ------------------------------------------------------------------ statistics

def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    error = predicted - actual
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "R2": r2,
    }


def within_tolerance(value: float, reference: float, tolerance: float) -> bool:
    if reference == 0:
        return abs(value) <= tolerance
    return abs(value - reference) / abs(reference) <= tolerance


def spearman(a, b) -> float:
    a, b = pd.Series(np.asarray(a)).rank(), pd.Series(np.asarray(b)).rank()
    return float(a.corr(b)) if a.nunique() > 1 and b.nunique() > 1 else np.nan


# correlation between x and y after removing the linear effect of the control columns from both -
# isolates one feature's own relationship with the target instead of a raw, possibly confounded pairwise correlation
def partial_correlation(x, y, controls: pd.DataFrame) -> float:
    z = np.column_stack([np.ones(len(controls)), controls.to_numpy(dtype=float)])

    def residual(v):
        coef, *_ = np.linalg.lstsq(z, np.asarray(v, dtype=float), rcond=None)
        return np.asarray(v, dtype=float) - z @ coef

    return float(np.corrcoef(residual(x), residual(y))[0, 1])


# --------------------------------------------------------------------- figures

def new_figure(heading: str, xlabel: str, ylabel: str, size=(6.5, 5)):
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


# ------------------------------------------------------------------- models and db

# the real model loader: joblib pipelines, hash-verified against component2_model_metadata.json
def load_deployed_models():
    from backend.app.ml.component_2_coagulation import model_loader
    return model_loader.get_models()


# the real service module (inference, alerts, stages, acid stock) - importing it opens no database connection
def load_service():
    from backend.app.services import coagulation_service
    return coagulation_service


# an in-memory CoagulationRecommendation row, never added to a session
def make_record(**fields):
    from backend.app.database.models import CoagulationRecommendation
    return CoagulationRecommendation(**fields)


# a throwaway Postgres database on the project's own Postgres server, for the acid-stock and
# status-transition checks - dropped again when the script is done, the project's own
# rubber_research database is never opened. Use as "with memory_session() as db:"
@contextlib.contextmanager
def memory_session():
    import uuid

    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import Session
    from backend.app.core.config import settings
    from backend.app.database.models.coagulation import CoagulationAcidStock, CoagulationRecommendation
    from backend.app.database.session import Base

    admin_url = (f"postgresql+psycopg://{settings.postgres_user}:{settings.postgres_password}"
                 f"@{settings.postgres_host}:{settings.postgres_port}/postgres")
    db_name = f"component2_validation_{uuid.uuid4().hex[:12]}"

    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    admin_engine.dispose()

    engine = create_engine(
        f"postgresql+psycopg://{settings.postgres_user}:{settings.postgres_password}"
        f"@{settings.postgres_host}:{settings.postgres_port}/{db_name}")
    Base.metadata.create_all(engine, tables=[
        CoagulationRecommendation.__table__, CoagulationAcidStock.__table__])
    session = Session(bind=engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()
        admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
        with admin_engine.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}"'))
        admin_engine.dispose()
