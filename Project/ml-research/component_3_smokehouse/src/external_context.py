"""
Component 3 - external context (rain condition and month of the year).

Shared by every stage so the definitions are identical everywhere,
including the backend feature builder (which mirrors them exactly).

* Rain_Condition  - raw categorical column added by Stage 00
                    (GENERATED climatological reconstruction, see
                    src/00_add_rain_condition.py). Optional at runtime.
* Rain_Level      - Stage-07 ordinal encoding of Rain_Condition
                    (0 = No Rain ... 3 = Heavy Rain). Missing when the
                    rain condition is unknown; the model pipeline's
                    median imputer (fitted on Development only) fills it.
* Month           - Stage-07 month of the year (1-12) taken from the
                    reading Timestamp (site local time). No extra raw
                    column is needed.
"""

from __future__ import annotations

import pandas as pd

RAIN_COLUMN = "Rain_Condition"
RAIN_LEVEL_COLUMN = "Rain_Level"
MONTH_COLUMN = "Month"

RAIN_CATEGORIES = ["No Rain", "Light Rain", "Moderate Rain", "Heavy Rain"]
RAIN_LEVELS = {name: level for level, name in enumerate(RAIN_CATEGORIES)}


def rain_level(series: pd.Series) -> pd.Series:
    """Ordinal rain level; unknown / missing conditions stay missing (NaN)."""
    return series.map(RAIN_LEVELS).astype("float64")


def month_of_year(timestamps: pd.Series) -> pd.Series:
    """Month of the year (1-12) of each reading timestamp."""
    return pd.to_datetime(timestamps, errors="coerce").dt.month.astype("float64")


def rain_structure_checks(df: pd.DataFrame) -> list[tuple[str, bool]]:
    """Structural checks of the raw Rain_Condition column (no target use)."""
    exists = RAIN_COLUMN in df.columns
    if not exists:
        return [("Rain_Condition column exists", False)]
    rain = df[RAIN_COLUMN]
    shared = (
        df.groupby(["Smokehouse_ID", "Timestamp"])[RAIN_COLUMN].nunique(dropna=False).max() == 1
    )
    return [
        ("Rain_Condition column exists", True),
        ("Rain_Condition has no missing values in the research dataset", int(rain.isna().sum()) == 0),
        (
            "Rain_Condition uses only the four documented categories",
            set(rain.dropna().unique()) <= set(RAIN_CATEGORIES),
        ),
        (
            "All layers of a smokehouse share the rain condition at each timestamp",
            bool(shared),
        ),
        ("Timestamp parses to a valid month for every row", bool(month_of_year(df["Timestamp"]).notna().all())),
    ]


def rain_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Row counts and shares per rain category (ordered)."""
    counts = df[RAIN_COLUMN].value_counts().reindex(RAIN_CATEGORIES, fill_value=0)
    return pd.DataFrame({
        "Rain_Condition": counts.index,
        "Rain_Level": [RAIN_LEVELS[name] for name in counts.index],
        "Rows": counts.to_numpy(),
        "Share": (counts / max(len(df), 1)).round(6).to_numpy(),
    })
