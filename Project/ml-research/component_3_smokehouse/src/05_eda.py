from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from external_context import (
    RAIN_CATEGORIES,
    RAIN_COLUMN,
    month_of_year,
)


# ============================================================
# COMPONENT 3 - STAGE 05: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
#
# Purpose:
#   Explore the preprocessed Component 3 dataset before
#   temporal analysis and feature engineering.
#
# This stage investigates:
#   - numeric distributions
#   - layer and smokehouse differences
#   - sequence-level drying-duration patterns
#   - regression-target relationships
#   - fire-risk class imbalance
#   - environmental conditions associated with fire-risk labels
#
# Important:
#   - This stage is DESCRIPTIVE, not predictive.
#   - NO model is trained.
#   - NO feature selection is performed.
#   - NO rolling / lag features are created.
#   - NO train/test split is performed.
#   - NO causal claims are made from correlations.
#
# Leakage reminder:
#   Actual_Total_Drying_Time may be inspected descriptively
#   because it is part of the research dataset, but it MUST
#   NOT become a deployed predictor of Remaining_Drying_Time.
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "Component3_Dataset_Preprocessed.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "reports"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "05_eda"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. OUTPUT FILES
# ============================================================

REPORT_PATH = (
    REPORT_DIR
    / "05_eda_report.txt"
)

CHECKS_PATH = (
    REPORT_DIR
    / "05_eda_checks.csv"
)

NUMERIC_SUMMARY_PATH = (
    REPORT_DIR
    / "05_numeric_summary.csv"
)

LAYER_SUMMARY_PATH = (
    REPORT_DIR
    / "05_layer_eda_summary.csv"
)

SMOKEHOUSE_SUMMARY_PATH = (
    REPORT_DIR
    / "05_smokehouse_eda_summary.csv"
)

SEQUENCE_SUMMARY_PATH = (
    REPORT_DIR
    / "05_sequence_summary.csv"
)

CORRELATION_PATH = (
    REPORT_DIR
    / "05_numeric_correlations.csv"
)

REGRESSION_RELATIONSHIP_PATH = (
    REPORT_DIR
    / "05_regression_target_relationships.csv"
)

FIRE_ROW_SUMMARY_PATH = (
    REPORT_DIR
    / "05_fire_risk_row_summary.csv"
)

FIRE_ASSESSMENT_SUMMARY_PATH = (
    REPORT_DIR
    / "05_fire_risk_assessment_summary.csv"
)

FIRE_ASSESSMENT_ENV_PATH = (
    REPORT_DIR
    / "05_fire_risk_assessment_environment.csv"
)

RAIN_RELATIONSHIP_PATH = (
    REPORT_DIR
    / "05_rain_condition_relationships.csv"
)

MONTH_RELATIONSHIP_PATH = (
    REPORT_DIR
    / "05_month_relationships.csv"
)


# ============================================================
# 3. EXPECTED STRUCTURE
# ============================================================

EXPECTED_ROWS = 24463

EXPECTED_COLUMNS = [
    "Smokehouse_ID",
    "Timestamp",
    "Batch_ID",
    "Layer_ID",
    "Temperature_C",
    "Humidity_%",
    "Elapsed_Drying_Hours",
    "Number_of_Sheets",
    "Layer_Area_m2",
    "Temperature_Change",
    "Humidity_Change",
    "Temperature_Trend",
    "Humidity_Trend",
    "Actual_Total_Drying_Time",
    "Remaining_Drying_Time",
    "Fire_Risk_Label",
    "Fire_Risk_Assessment_Timestamp",
    "Smokehouse_Volume_m3",
    "Rain_Condition",
]

# Stage-04 processed output (19 columns, incl. Rain_Condition).
EXPECTED_PROCESSED_SHA256 = (
    "4cffa16bb136af7191c1ccae2b2e5e02"
    "8100ac849a35e47d753213bd376a2e2e"
)

VOLUME_COLUMN = "Smokehouse_Volume_m3"

# Fixed smokehouse-level values from an ASSUMED dimensional
# scenario (UNVERIFIED, pending physical measurement).
EXPECTED_VOLUMES_M3 = {
    "SH01": 33.08,
    "SH02": 39.60,
}

SEQUENCE_KEY = [
    "Smokehouse_ID",
    "Batch_ID",
    "Layer_ID",
]


# ============================================================
# 4. LOAD PREPROCESSED DATASET
# ============================================================

print("=" * 78)
print("COMPONENT 3 - STAGE 05: EXPLORATORY DATA ANALYSIS")
print("=" * 78)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"\nPreprocessed dataset not found:\n{DATA_PATH}\n\n"
        "Run Stage 04 first."
    )

with open(DATA_PATH, "rb") as file:
    processed_sha256 = hashlib.sha256(
        file.read()
    ).hexdigest()

df = pd.read_csv(DATA_PATH)

print("\nPreprocessed dataset loaded successfully.")


# ============================================================
# 5. TYPE CONVERSION
# ============================================================

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    errors="raise",
)

df[
    "Fire_Risk_Assessment_Timestamp"
] = pd.to_datetime(
    df[
        "Fire_Risk_Assessment_Timestamp"
    ],
    errors="raise",
)

numeric_columns = [
    "Temperature_C",
    "Humidity_%",
    "Elapsed_Drying_Hours",
    "Number_of_Sheets",
    "Layer_Area_m2",
    "Temperature_Change",
    "Humidity_Change",
    "Actual_Total_Drying_Time",
    "Remaining_Drying_Time",
    VOLUME_COLUMN,
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )


# ============================================================
# 6. INPUT INTEGRITY CHECKS
# ============================================================

row_count_ok = (
    len(df)
    == EXPECTED_ROWS
)

processed_hash_ok = (
    processed_sha256
    == EXPECTED_PROCESSED_SHA256
)

schema_ok = (
    list(df.columns)
    == EXPECTED_COLUMNS
)

missing_cells = int(
    df[
        EXPECTED_COLUMNS
    ]
    .isna()
    .sum()
    .sum()
)

duplicate_rows = int(
    df.duplicated(
        keep=False
    ).sum()
)

duplicate_observation_keys = int(
    df.duplicated(
        subset=SEQUENCE_KEY + ["Timestamp"],
        keep="first",
    ).sum()
)


# ============================================================
# 7. NUMERIC DESCRIPTIVE STATISTICS
# ============================================================

eda_numeric_columns = [
    "Temperature_C",
    "Humidity_%",
    "Elapsed_Drying_Hours",
    "Number_of_Sheets",
    "Layer_Area_m2",
    "Temperature_Change",
    "Humidity_Change",
    "Actual_Total_Drying_Time",
    "Remaining_Drying_Time",
    VOLUME_COLUMN,
]

numeric_summary = (
    df[
        eda_numeric_columns
    ]
    .describe(
        percentiles=[
            0.01,
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
            0.99,
        ]
    )
    .T
    .reset_index()
    .rename(
        columns={
            "index": "Column"
        }
    )
)

numeric_summary.to_csv(
    NUMERIC_SUMMARY_PATH,
    index=False,
)


# ============================================================
# 8. LAYER-LEVEL EDA
# ============================================================
#
# Environment = row-level summary.
# Drying duration = sequence-level summary so longer sequences
# do not receive additional weight.

layer_environment = (
    df.groupby(
        "Layer_ID"
    )
    .agg(
        Records=(
            "Timestamp",
            "size",
        ),
        Mean_Temperature_C=(
            "Temperature_C",
            "mean",
        ),
        SD_Temperature_C=(
            "Temperature_C",
            "std",
        ),
        Mean_Humidity_pct=(
            "Humidity_%",
            "mean",
        ),
        SD_Humidity_pct=(
            "Humidity_%",
            "std",
        ),
        Mean_Temperature_Change=(
            "Temperature_Change",
            "mean",
        ),
        Mean_Humidity_Change=(
            "Humidity_Change",
            "mean",
        ),
        Mean_Remaining_Drying_Time=(
            "Remaining_Drying_Time",
            "mean",
        ),
    )
    .reset_index()
)

sequence_duration_base = (
    df[
        SEQUENCE_KEY
        + [
            "Number_of_Sheets",
            "Layer_Area_m2",
            "Actual_Total_Drying_Time",
        ]
    ]
    .drop_duplicates(
        subset=SEQUENCE_KEY
    )
)

layer_duration = (
    sequence_duration_base
    .groupby(
        "Layer_ID"
    )
    .agg(
        Sequences=(
            "Actual_Total_Drying_Time",
            "size",
        ),
        Mean_Total_Drying_Hours=(
            "Actual_Total_Drying_Time",
            "mean",
        ),
        SD_Total_Drying_Hours=(
            "Actual_Total_Drying_Time",
            "std",
        ),
        Min_Total_Drying_Hours=(
            "Actual_Total_Drying_Time",
            "min",
        ),
        Max_Total_Drying_Hours=(
            "Actual_Total_Drying_Time",
            "max",
        ),
        Mean_Number_of_Sheets=(
            "Number_of_Sheets",
            "mean",
        ),
    )
    .reset_index()
)

layer_summary = layer_environment.merge(
    layer_duration,
    on="Layer_ID",
    how="left",
)

layer_summary.to_csv(
    LAYER_SUMMARY_PATH,
    index=False,
)


# ============================================================
# 9. SMOKEHOUSE-LEVEL EDA
# ============================================================

smokehouse_environment = (
    df.groupby(
        "Smokehouse_ID"
    )
    .agg(
        Records=(
            "Timestamp",
            "size",
        ),
        Batches=(
            "Batch_ID",
            "nunique",
        ),
        Mean_Temperature_C=(
            "Temperature_C",
            "mean",
        ),
        Mean_Humidity_pct=(
            "Humidity_%",
            "mean",
        ),
        Mean_Remaining_Drying_Time=(
            "Remaining_Drying_Time",
            "mean",
        ),
        Layer_Area_m2=(
            "Layer_Area_m2",
            "first",
        ),
        Smokehouse_Volume_m3=(
            VOLUME_COLUMN,
            "first",
        ),
        Unique_Volume_Values=(
            VOLUME_COLUMN,
            "nunique",
        ),
    )
    .reset_index()
)

sequence_smokehouse_duration = (
    sequence_duration_base
    .groupby(
        "Smokehouse_ID"
    )
    .agg(
        Sequences=(
            "Actual_Total_Drying_Time",
            "size",
        ),
        Mean_Total_Drying_Hours=(
            "Actual_Total_Drying_Time",
            "mean",
        ),
        SD_Total_Drying_Hours=(
            "Actual_Total_Drying_Time",
            "std",
        ),
        Min_Total_Drying_Hours=(
            "Actual_Total_Drying_Time",
            "min",
        ),
        Max_Total_Drying_Hours=(
            "Actual_Total_Drying_Time",
            "max",
        ),
    )
    .reset_index()
)

smokehouse_summary = (
    smokehouse_environment
    .merge(
        sequence_smokehouse_duration,
        on="Smokehouse_ID",
        how="left",
    )
)

smokehouse_summary.to_csv(
    SMOKEHOUSE_SUMMARY_PATH,
    index=False,
)


# ============================================================
# 10. BATCH x LAYER SEQUENCE SUMMARY
# ============================================================

sequence_summary = (
    df.groupby(
        SEQUENCE_KEY
    )
    .agg(
        Records=(
            "Timestamp",
            "size",
        ),
        Start_Timestamp=(
            "Timestamp",
            "min",
        ),
        End_Timestamp=(
            "Timestamp",
            "max",
        ),
        Mean_Temperature_C=(
            "Temperature_C",
            "mean",
        ),
        SD_Temperature_C=(
            "Temperature_C",
            "std",
        ),
        Mean_Humidity_pct=(
            "Humidity_%",
            "mean",
        ),
        SD_Humidity_pct=(
            "Humidity_%",
            "std",
        ),
        Number_of_Sheets=(
            "Number_of_Sheets",
            "first",
        ),
        Layer_Area_m2=(
            "Layer_Area_m2",
            "first",
        ),
        Smokehouse_Volume_m3=(
            VOLUME_COLUMN,
            "first",
        ),
        Total_Drying_Hours=(
            "Actual_Total_Drying_Time",
            "first",
        ),
    )
    .reset_index()
)

sequence_summary.to_csv(
    SEQUENCE_SUMMARY_PATH,
    index=False,
)


# ============================================================
# 11. REGRESSION-TARGET RELATIONSHIPS
# ============================================================
#
# These are descriptive Pearson correlations only.
# Correlation does NOT imply causation.

regression_candidates = [
    "Temperature_C",
    "Humidity_%",
    "Elapsed_Drying_Hours",
    "Number_of_Sheets",
    "Layer_Area_m2",
    VOLUME_COLUMN,
    "Temperature_Change",
    "Humidity_Change",
]

regression_relationship_rows = []

for column in regression_candidates:

    valid = (
        df[
            [
                column,
                "Remaining_Drying_Time",
            ]
        ]
        .dropna()
    )

    pearson = float(
        valid[
            column
        ]
        .corr(
            valid[
                "Remaining_Drying_Time"
            ]
        )
    )

    regression_relationship_rows.append({
        "Predictor_For_Exploration": column,
        "Pearson_Correlation_With_Remaining_Drying_Time": pearson,
        "Absolute_Correlation": abs(
            pearson
        ),
        "Observation_Count": len(
            valid
        ),
    })

regression_relationships = (
    pd.DataFrame(
        regression_relationship_rows
    )
    .sort_values(
        "Absolute_Correlation",
        ascending=False,
    )
)

regression_relationships.to_csv(
    REGRESSION_RELATIONSHIP_PATH,
    index=False,
)


# ============================================================
# 12. GENERAL NUMERIC CORRELATION MATRIX
# ============================================================

correlation_columns = [
    "Temperature_C",
    "Humidity_%",
    "Elapsed_Drying_Hours",
    "Number_of_Sheets",
    "Layer_Area_m2",
    VOLUME_COLUMN,
    "Temperature_Change",
    "Humidity_Change",
    "Remaining_Drying_Time",
]

correlation_matrix = (
    df[
        correlation_columns
    ]
    .corr(
        method="pearson"
    )
)

correlation_matrix.to_csv(
    CORRELATION_PATH
)


# ============================================================
# 12B. SMOKEHOUSE VOLUME ANALYSIS
# ============================================================
#
# Smokehouse_Volume_m3 is a FIXED smokehouse-level property.
# With only two smokehouses there are only TWO independent
# volume values, regardless of the 24,463 rows. Volume (and area)
# are fully determined by Smokehouse_ID, so any correlation with
# drying time or fire risk reflects the SH01 vs SH02 difference
# and is NOT evidence of an independent physical volume effect.

volume_series = df[VOLUME_COLUMN]

volume_statistics = {
    "min": float(volume_series.min()),
    "max": float(volume_series.max()),
    "mean": float(volume_series.mean()),
    "median": float(volume_series.median()),
    "distinct_values": sorted(
        float(value)
        for value in volume_series.unique()
    ),
}

volume_by_smokehouse = (
    df.groupby("Smokehouse_ID")
    .agg(
        Records=(VOLUME_COLUMN, "size"),
        Volume_m3=(VOLUME_COLUMN, "first"),
        Unique_Volume_Values=(VOLUME_COLUMN, "nunique"),
        Layer_Area_m2=("Layer_Area_m2", "first"),
        Unique_Area_Values=("Layer_Area_m2", "nunique"),
    )
)

volume_unique_across_batches = int(
    df.groupby(["Smokehouse_ID", "Batch_ID"])[VOLUME_COLUMN]
    .first()
    .groupby(level=0)
    .nunique()
    .max()
)

volume_unique_across_layers = int(
    df.groupby(["Smokehouse_ID", "Layer_ID"])[VOLUME_COLUMN]
    .first()
    .groupby(level=0)
    .nunique()
    .max()
)

area_volume_pairs = (
    df.groupby(["Layer_Area_m2", VOLUME_COLUMN])
    .size()
    .reset_index(name="Rows")
)

volume_matches_expected = all(
    smokehouse in volume_by_smokehouse.index
    and int(volume_by_smokehouse.loc[smokehouse, "Unique_Volume_Values"]) == 1
    and abs(
        float(volume_by_smokehouse.loc[smokehouse, "Volume_m3"]) - expected
    ) < 1e-9
    for smokehouse, expected in EXPECTED_VOLUMES_M3.items()
)

is_sh02_indicator = (
    df["Smokehouse_ID"] == "SH02"
).astype(float)

volume_correlations = {
    "Smokehouse_ID (SH02 indicator)": float(
        volume_series.corr(is_sh02_indicator)
    ),
    "Layer_Area_m2": float(
        volume_series.corr(df["Layer_Area_m2"])
    ),
    "Number_of_Sheets": float(
        volume_series.corr(df["Number_of_Sheets"])
    ),
    "Temperature_C": float(
        volume_series.corr(df["Temperature_C"])
    ),
    "Humidity_%": float(
        volume_series.corr(df["Humidity_%"])
    ),
    "Remaining_Drying_Time": float(
        volume_series.corr(df["Remaining_Drying_Time"])
    ),
}

area_volume_perfectly_aligned = (
    len(area_volume_pairs) == 2
    and area_volume_pairs["Layer_Area_m2"].nunique() == 2
    and area_volume_pairs[VOLUME_COLUMN].nunique() == 2
)


# ============================================================
# 12C. EXTERNAL CONTEXT: RAIN CONDITION AND MONTH
# ============================================================
#
# Descriptive only. Rain_Condition is a GENERATED climatological
# reconstruction (Stage 00), so any association found here is a
# property of that reconstruction, not field evidence. Month is
# derived from Timestamp; only the months present can be described.

def external_context_summary(group_column, order=None):
    frame = df.assign(
        _Warning=(df["Fire_Risk_Label"] == "Warning"),
        _Critical=(df["Fire_Risk_Label"] == "Critical"),
    )
    summary = (
        frame.groupby(group_column)
        .agg(
            Rows=("Batch_ID", "size"),
            Batches_Present=("Batch_ID", "nunique"),
            Mean_Temperature_C=("Temperature_C", "mean"),
            Mean_Humidity_pct=("Humidity_%", "mean"),
            Mean_Remaining_Drying_Time=("Remaining_Drying_Time", "mean"),
            Mean_Actual_Total_Drying_Time=("Actual_Total_Drying_Time", "mean"),
            Warning_Row_Share=("_Warning", "mean"),
            Critical_Row_Share=("_Critical", "mean"),
        )
    )
    if order is not None:
        summary = summary.reindex(
            [value for value in order if value in summary.index]
        )
    return summary.round(4).reset_index()


rain_relationships = external_context_summary(
    RAIN_COLUMN,
    RAIN_CATEGORIES,
)

rain_relationships.to_csv(
    RAIN_RELATIONSHIP_PATH,
    index=False,
)

df["_Month"] = month_of_year(
    df["Timestamp"]
).astype(int)

month_relationships = external_context_summary(
    "_Month"
).rename(columns={"_Month": "Month"})

month_relationships.to_csv(
    MONTH_RELATIONSHIP_PATH,
    index=False,
)

df = df.drop(columns=["_Month"])

rain_level_numeric = df[RAIN_COLUMN].map(
    {name: level for level, name in enumerate(RAIN_CATEGORIES)}
)

rain_correlations = {
    "Humidity_%": float(rain_level_numeric.corr(df["Humidity_%"])),
    "Temperature_C": float(rain_level_numeric.corr(df["Temperature_C"])),
    "Remaining_Drying_Time": float(
        rain_level_numeric.corr(df["Remaining_Drying_Time"])
    ),
}

rain_domain_ok = (
    int(df[RAIN_COLUMN].isna().sum()) == 0
    and set(df[RAIN_COLUMN].unique()) <= set(RAIN_CATEGORIES)
)

month_coverage = sorted(
    int(value)
    for value in month_of_year(df["Timestamp"]).dropna().unique()
)


# ============================================================
# 13. FIRE-RISK ROW-LEVEL DISTRIBUTION
# ============================================================

fire_row_summary = (
    df[
        "Fire_Risk_Label"
    ]
    .value_counts()
    .rename_axis(
        "Fire_Risk_Label"
    )
    .reset_index(
        name="Row_Count"
    )
)

fire_row_summary[
    "Row_Percentage"
] = (
    fire_row_summary[
        "Row_Count"
    ]
    / len(df)
    * 100
)

fire_row_summary.to_csv(
    FIRE_ROW_SUMMARY_PATH,
    index=False,
)


# ============================================================
# 14. UNIQUE HOURLY FIRE-RISK ASSESSMENT EVENTS
# ============================================================
#
# Do not count the six carried-forward 10-minute rows as six
# independent keeper/expert assessments.

assessment_key = (
    SEQUENCE_KEY
    + [
        "Fire_Risk_Assessment_Timestamp"
    ]
)

assessment_events = (
    df.groupby(
        assessment_key,
        as_index=False,
    )
    .agg(
        Fire_Risk_Label=(
            "Fire_Risk_Label",
            "first",
        ),
        Window_Mean_Temperature_C=(
            "Temperature_C",
            "mean",
        ),
        Window_Min_Temperature_C=(
            "Temperature_C",
            "min",
        ),
        Window_Max_Temperature_C=(
            "Temperature_C",
            "max",
        ),
        Window_Mean_Humidity_pct=(
            "Humidity_%",
            "mean",
        ),
        Window_Min_Humidity_pct=(
            "Humidity_%",
            "min",
        ),
        Window_Max_Humidity_pct=(
            "Humidity_%",
            "max",
        ),
        Window_Mean_Elapsed_Hours=(
            "Elapsed_Drying_Hours",
            "mean",
        ),
        Window_Mean_Temperature_Change=(
            "Temperature_Change",
            "mean",
        ),
        Window_Mean_Humidity_Change=(
            "Humidity_Change",
            "mean",
        ),
        Sensor_Rows_In_Assessment=(
            "Timestamp",
            "size",
        ),
    )
)

fire_assessment_summary = (
    assessment_events[
        "Fire_Risk_Label"
    ]
    .value_counts()
    .rename_axis(
        "Fire_Risk_Label"
    )
    .reset_index(
        name="Assessment_Count"
    )
)

fire_assessment_summary[
    "Assessment_Percentage"
] = (
    fire_assessment_summary[
        "Assessment_Count"
    ]
    / len(
        assessment_events
    )
    * 100
)

fire_assessment_summary.to_csv(
    FIRE_ASSESSMENT_SUMMARY_PATH,
    index=False,
)


# ============================================================
# 15. FIRE-RISK ENVIRONMENTAL SUMMARY
# ============================================================

fire_assessment_environment = (
    assessment_events
    .groupby(
        "Fire_Risk_Label"
    )
    .agg(
        Assessment_Count=(
            "Fire_Risk_Label",
            "size",
        ),
        Mean_Temperature_C=(
            "Window_Mean_Temperature_C",
            "mean",
        ),
        Mean_Humidity_pct=(
            "Window_Mean_Humidity_pct",
            "mean",
        ),
        Mean_Elapsed_Hours=(
            "Window_Mean_Elapsed_Hours",
            "mean",
        ),
        Median_Elapsed_Hours=(
            "Window_Mean_Elapsed_Hours",
            "median",
        ),
        Mean_Temperature_Change=(
            "Window_Mean_Temperature_Change",
            "mean",
        ),
        Mean_Humidity_Change=(
            "Window_Mean_Humidity_Change",
            "mean",
        ),
    )
    .reset_index()
)

risk_order = pd.CategoricalDtype(
    [
        "Normal",
        "Warning",
        "Critical",
    ],
    ordered=True,
)

fire_assessment_environment[
    "Fire_Risk_Label"
] = (
    fire_assessment_environment[
        "Fire_Risk_Label"
    ]
    .astype(
        risk_order
    )
)

fire_assessment_environment = (
    fire_assessment_environment
    .sort_values(
        "Fire_Risk_Label"
    )
)

fire_assessment_environment.to_csv(
    FIRE_ASSESSMENT_ENV_PATH,
    index=False,
)


# ============================================================
# 16. FIGURE HELPERS
# ============================================================

def save_current_figure(
    filename,
):
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR
        / filename,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()


# ============================================================
# 17. FIGURES - EACH FIGURE IS INDEPENDENT
# ============================================================

# Figure 1: Temperature distribution
plt.figure(
    figsize=(8, 5)
)
plt.hist(
    df[
        "Temperature_C"
    ],
    bins=35,
)
plt.xlabel(
    "Temperature (°C)"
)
plt.ylabel(
    "Frequency"
)
plt.title(
    "Temperature Distribution"
)
save_current_figure(
    "05_01_temperature_distribution.png"
)


# Figure 2: Humidity distribution
plt.figure(
    figsize=(8, 5)
)
plt.hist(
    df[
        "Humidity_%"
    ],
    bins=35,
)
plt.xlabel(
    "Relative Humidity (%)"
)
plt.ylabel(
    "Frequency"
)
plt.title(
    "Humidity Distribution"
)
save_current_figure(
    "05_02_humidity_distribution.png"
)


# Figure 3: Remaining drying time distribution
plt.figure(
    figsize=(8, 5)
)
plt.hist(
    df[
        "Remaining_Drying_Time"
    ],
    bins=35,
)
plt.xlabel(
    "Remaining Drying Time (hours)"
)
plt.ylabel(
    "Frequency"
)
plt.title(
    "Remaining Drying Time Distribution"
)
save_current_figure(
    "05_03_remaining_time_distribution.png"
)


# Figure 4: Temperature by layer
layer_order = [
    "L1",
    "L2",
    "L3",
]

temperature_by_layer = [
    df.loc[
        df[
            "Layer_ID"
        ]
        == layer,
        "Temperature_C",
    ]
    .to_numpy()
    for layer in layer_order
]

plt.figure(
    figsize=(8, 5)
)
plt.boxplot(
    temperature_by_layer,
    tick_labels=layer_order,
)
plt.xlabel(
    "Layer"
)
plt.ylabel(
    "Temperature (°C)"
)
plt.title(
    "Temperature by Smokehouse Layer"
)
save_current_figure(
    "05_04_temperature_by_layer.png"
)


# Figure 5: Humidity by layer
humidity_by_layer = [
    df.loc[
        df[
            "Layer_ID"
        ]
        == layer,
        "Humidity_%",
    ]
    .to_numpy()
    for layer in layer_order
]

plt.figure(
    figsize=(8, 5)
)
plt.boxplot(
    humidity_by_layer,
    tick_labels=layer_order,
)
plt.xlabel(
    "Layer"
)
plt.ylabel(
    "Relative Humidity (%)"
)
plt.title(
    "Humidity by Smokehouse Layer"
)
save_current_figure(
    "05_05_humidity_by_layer.png"
)


# Figure 6: Sequence-level total drying time by layer
duration_by_layer = [
    sequence_summary.loc[
        sequence_summary[
            "Layer_ID"
        ]
        == layer,
        "Total_Drying_Hours",
    ]
    .to_numpy()
    for layer in layer_order
]

plt.figure(
    figsize=(8, 5)
)
plt.boxplot(
    duration_by_layer,
    tick_labels=layer_order,
)
plt.xlabel(
    "Layer"
)
plt.ylabel(
    "Total Drying Time (hours)"
)
plt.title(
    "Total Drying Time by Layer (36 Sequences)"
)
save_current_figure(
    "05_06_total_drying_time_by_layer.png"
)


# Figure 7: Fire-risk row distribution
fire_row_plot = (
    fire_row_summary
    .set_index(
        "Fire_Risk_Label"
    )
    .reindex(
        [
            "Normal",
            "Warning",
            "Critical",
        ]
    )
)

plt.figure(
    figsize=(8, 5)
)
plt.bar(
    fire_row_plot.index,
    fire_row_plot[
        "Row_Count"
    ],
)
plt.xlabel(
    "Fire Risk Label"
)
plt.ylabel(
    "Sensor Rows"
)
plt.title(
    "Fire-Risk Distribution at 10-Minute Row Level"
)
save_current_figure(
    "05_07_fire_risk_row_distribution.png"
)


# Figure 8: Unique hourly fire-risk assessments
assessment_plot = (
    fire_assessment_summary
    .set_index(
        "Fire_Risk_Label"
    )
    .reindex(
        [
            "Normal",
            "Warning",
            "Critical",
        ]
    )
)

plt.figure(
    figsize=(8, 5)
)
plt.bar(
    assessment_plot.index,
    assessment_plot[
        "Assessment_Count"
    ],
)
plt.xlabel(
    "Fire Risk Label"
)
plt.ylabel(
    "Unique Hourly Assessments"
)
plt.title(
    "Fire-Risk Distribution at Hourly Assessment Level"
)
save_current_figure(
    "05_08_fire_risk_assessment_distribution.png"
)


# Figure 9: Temperature vs remaining drying time
plot_sample = (
    df.iloc[
        ::10
    ]
)

plt.figure(
    figsize=(8, 5)
)
plt.scatter(
    plot_sample[
        "Temperature_C"
    ],
    plot_sample[
        "Remaining_Drying_Time"
    ],
    alpha=0.25,
    s=12,
)
plt.xlabel(
    "Temperature (°C)"
)
plt.ylabel(
    "Remaining Drying Time (hours)"
)
plt.title(
    "Temperature vs Remaining Drying Time"
)
save_current_figure(
    "05_09_temperature_vs_remaining_time.png"
)


# Figure 10: Humidity vs remaining drying time
plt.figure(
    figsize=(8, 5)
)
plt.scatter(
    plot_sample[
        "Humidity_%"
    ],
    plot_sample[
        "Remaining_Drying_Time"
    ],
    alpha=0.25,
    s=12,
)
plt.xlabel(
    "Relative Humidity (%)"
)
plt.ylabel(
    "Remaining Drying Time (hours)"
)
plt.title(
    "Humidity vs Remaining Drying Time"
)
save_current_figure(
    "05_10_humidity_vs_remaining_time.png"
)


# Figure: inside humidity by outdoor rain condition
plt.figure(
    figsize=(8, 5)
)
plt.boxplot(
    [
        df.loc[df[RAIN_COLUMN] == name, "Humidity_%"].dropna()
        for name in RAIN_CATEGORIES
    ],
    tick_labels=RAIN_CATEGORIES,
)
plt.ylabel("Humidity (%)")
plt.title("Smokehouse humidity by rain condition (rain generated, Stage 00)")
save_current_figure(
    "05_11_humidity_by_rain_condition.png"
)

# Figure: fire-risk row share by rain condition
plt.figure(
    figsize=(8, 5)
)
x_positions = np.arange(len(rain_relationships))
plt.bar(
    x_positions - 0.2,
    rain_relationships["Warning_Row_Share"],
    width=0.4,
    label="Warning",
)
plt.bar(
    x_positions + 0.2,
    rain_relationships["Critical_Row_Share"],
    width=0.4,
    label="Critical",
)
plt.xticks(x_positions, rain_relationships[RAIN_COLUMN])
plt.ylabel("Share of rows")
plt.title("Fire-risk label share by rain condition")
plt.legend()
save_current_figure(
    "05_12_fire_risk_by_rain_condition.png"
)


# ============================================================
# 18. KEY DESCRIPTIVE FINDINGS
# ============================================================

sequence_temp_duration_corr = float(
    sequence_summary[
        "Mean_Temperature_C"
    ]
    .corr(
        sequence_summary[
            "Total_Drying_Hours"
        ]
    )
)

sequence_humidity_duration_corr = float(
    sequence_summary[
        "Mean_Humidity_pct"
    ]
    .corr(
        sequence_summary[
            "Total_Drying_Hours"
        ]
    )
)

layer_duration_means = (
    layer_summary
    .set_index(
        "Layer_ID"
    )[
        "Mean_Total_Drying_Hours"
    ]
    .to_dict()
)

assessment_count = len(
    assessment_events
)

warning_assessments = int(
    (
        assessment_events[
            "Fire_Risk_Label"
        ]
        == "Warning"
    ).sum()
)

critical_assessments = int(
    (
        assessment_events[
            "Fire_Risk_Label"
        ]
        == "Critical"
    ).sum()
)


# ============================================================
# 19. PASS / FAIL CHECKS
# ============================================================

checks = [
    {
        "Check": "Expected row count",
        "Status": (
            "PASS"
            if row_count_ok
            else "FAIL"
        ),
        "Details": (
            f"Rows={len(df):,}"
        ),
    },
    {
        "Check": "Processed dataset SHA-256 matches Stage-04 output",
        "Status": (
            "PASS"
            if processed_hash_ok
            else "FAIL"
        ),
        "Details": processed_sha256,
    },
    {
        "Check": "Expected 19-column schema",
        "Status": (
            "PASS"
            if schema_ok
            else "FAIL"
        ),
        "Details": (
            f"Columns={len(df.columns)}"
        ),
    },
    {
        "Check": "Volume fixed per smokehouse "
                 "(SH01=33.08, SH02=39.60; UNVERIFIED scenario)",
        "Status": (
            "PASS"
            if volume_matches_expected
            else "FAIL"
        ),
        "Details": (
            f"{volume_by_smokehouse['Volume_m3'].to_dict()}"
        ),
    },
    {
        "Check": "Volume constant across batches and layers",
        "Status": (
            "PASS"
            if volume_unique_across_batches == 1
            and volume_unique_across_layers == 1
            else "FAIL"
        ),
        "Details": (
            f"Max unique per smokehouse: batches="
            f"{volume_unique_across_batches}, layers="
            f"{volume_unique_across_layers}"
        ),
    },
    {
        "Check": "Preprocessed dataset has no missing cells",
        "Status": (
            "PASS"
            if missing_cells == 0
            else "FAIL"
        ),
        "Details": (
            f"Missing cells={missing_cells}"
        ),
    },
    {
        "Check": "No exact duplicates",
        "Status": (
            "PASS"
            if duplicate_rows == 0
            else "FAIL"
        ),
        "Details": (
            f"Duplicate members={duplicate_rows}"
        ),
    },
    {
        "Check": "No duplicate observation keys",
        "Status": (
            "PASS"
            if duplicate_observation_keys == 0
            else "FAIL"
        ),
        "Details": (
            f"Extra keys="
            f"{duplicate_observation_keys}"
        ),
    },
    {
        "Check": "Expected 36 Batch-Layer sequences",
        "Status": (
            "PASS"
            if len(sequence_summary) == 36
            else "FAIL"
        ),
        "Details": (
            f"Sequences="
            f"{len(sequence_summary)}"
        ),
    },
    {
        "Check": "Expected 4,098 unique hourly fire-risk assessments",
        "Status": (
            "PASS"
            if assessment_count == 4098
            else "FAIL"
        ),
        "Details": (
            f"Assessments="
            f"{assessment_count:,}"
        ),
    },
    {
        "Check": "Expected Warning assessment count",
        "Status": (
            "PASS"
            if warning_assessments == 156
            else "FAIL"
        ),
        "Details": (
            f"Warning assessments="
            f"{warning_assessments}"
        ),
    },
    {
        "Check": "Expected Critical assessment count",
        "Status": (
            "PASS"
            if critical_assessments == 26
            else "FAIL"
        ),
        "Details": (
            f"Critical assessments="
            f"{critical_assessments}"
        ),
    },
    {
        "Check": "Rain_Condition complete and within documented categories",
        "Status": (
            "PASS"
            if rain_domain_ok
            else "FAIL"
        ),
        "Details": (
            df[RAIN_COLUMN].value_counts().to_dict()
        ),
    },
    {
        "Check": "Month derivable from Timestamp for every row",
        "Status": (
            "PASS"
            if month_of_year(df["Timestamp"]).notna().all()
            else "FAIL"
        ),
        "Details": f"Months present={month_coverage}",
    },
]

checks_df = pd.DataFrame(
    checks
)

checks_df.to_csv(
    CHECKS_PATH,
    index=False,
)

failed_checks = checks_df[
    checks_df[
        "Status"
    ]
    == "FAIL"
]

overall_status = (
    "PASS"
    if len(
        failed_checks
    ) == 0
    else "FAIL"
)


# ============================================================
# 20. CONSOLE OUTPUT
# ============================================================

print(
    "\n--- INPUT DATASET ---"
)

print(
    f"Rows / columns                   : "
    f"{len(df):,} / {len(df.columns)}"
)

print(
    f"Missing cells                    : "
    f"{missing_cells}"
)

print(
    f"Batch-Layer sequences            : "
    f"{len(sequence_summary)}"
)

print(
    f"Processed SHA-256                : "
    f"{processed_sha256}"
)


print(
    "\n--- LAYER SUMMARY ---"
)

print(
    layer_summary[
        [
            "Layer_ID",
            "Mean_Temperature_C",
            "Mean_Humidity_pct",
            "Mean_Total_Drying_Hours",
        ]
    ]
    .round(3)
    .to_string(
        index=False
    )
)


print(
    "\n--- SEQUENCE-LEVEL DRYING RELATIONSHIPS ---"
)

print(
    f"Mean temperature vs total drying : "
    f"{sequence_temp_duration_corr:.4f}"
)

print(
    f"Mean humidity vs total drying    : "
    f"{sequence_humidity_duration_corr:.4f}"
)


print(
    "\n--- REGRESSION TARGET RELATIONSHIPS ---"
)

print(
    regression_relationships[
        [
            "Predictor_For_Exploration",
            "Pearson_Correlation_With_Remaining_Drying_Time",
        ]
    ]
    .round(4)
    .to_string(
        index=False
    )
)


print(
    "\n--- SMOKEHOUSE VOLUME ---"
)

print(
    f"Min / Max / Mean / Median        : "
    f"{volume_statistics['min']:.2f} / "
    f"{volume_statistics['max']:.2f} / "
    f"{volume_statistics['mean']:.4f} / "
    f"{volume_statistics['median']:.2f} m3"
)

print(
    volume_by_smokehouse
    .to_string()
)

for name, value in volume_correlations.items():
    print(
        f"corr(volume, {name}) = {value:.4f}"
    )


print(
    "\n--- FIRE-RISK DISTRIBUTION ---"
)

print(
    f"Row-level records                : "
    f"{len(df):,}"
)

print(
    f"Unique hourly assessments        : "
    f"{assessment_count:,}"
)

print(
    fire_assessment_summary
    .round(
        {
            "Assessment_Percentage": 4
        }
    )
    .to_string(
        index=False
    )
)


print(
    "\n--- FIRE-RISK ENVIRONMENTAL SUMMARY ---"
)

print(
    fire_assessment_environment
    .round(3)
    .to_string(
        index=False
    )
)


print(
    "\n--- FIGURES CREATED ---"
)

print(
    f"Figure directory:\n"
    f"{FIGURE_DIR}"
)


# ============================================================
# 21. HUMAN-READABLE EDA REPORT
# ============================================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8",
) as report:

    report.write(
        "COMPONENT 3 - STAGE 05: EXPLORATORY DATA ANALYSIS\n"
    )

    report.write(
        "=" * 78
        + "\n\n"
    )

    report.write(
        f"OVERALL STATUS: "
        f"{overall_status}\n\n"
    )

    report.write(
        "INPUT DATASET\n"
        "-------------\n"
    )

    report.write(
        "Dataset: "
        "Component3_Dataset_Preprocessed.csv\n"
    )

    report.write(
        f"Rows: "
        f"{len(df):,}\n"
    )

    report.write(
        f"Columns: "
        f"{len(df.columns)}\n"
    )

    report.write(
        f"Missing cells: "
        f"{missing_cells}\n"
    )

    report.write(
        f"Processed SHA-256: "
        f"{processed_sha256}\n\n"
    )

    report.write(
        "LAYER-LEVEL PATTERN\n"
        "-------------------\n"
    )

    report.write(
        layer_summary[
            [
                "Layer_ID",
                "Mean_Temperature_C",
                "Mean_Humidity_pct",
                "Mean_Total_Drying_Hours",
            ]
        ]
        .round(4)
        .to_string(
            index=False
        )
    )

    report.write(
        "\n\n"
    )

    report.write(
        "SEQUENCE-LEVEL DRYING RELATIONSHIPS\n"
        "-----------------------------------\n"
    )

    report.write(
        f"Mean temperature vs total drying "
        f"time correlation: "
        f"{sequence_temp_duration_corr:.6f}\n"
    )

    report.write(
        f"Mean humidity vs total drying "
        f"time correlation: "
        f"{sequence_humidity_duration_corr:.6f}\n"
    )

    report.write(
        "Interpretation: these are descriptive associations "
        "across the 36 Batch x Layer sequences. They do not "
        "establish causation.\n\n"
    )

    report.write(
        "REGRESSION-TARGET RELATIONSHIPS\n"
        "-------------------------------\n"
    )

    report.write(
        regression_relationships
        .round(6)
        .to_string(
            index=False
        )
    )

    report.write(
        "\n\n"
    )

    report.write(
        "SMOKEHOUSE VOLUME\n"
        "-----------------\n"
    )

    report.write(
        f"Column: {VOLUME_COLUMN} (cubic metres, m3)\n"
        f"Min: {volume_statistics['min']:.2f}  "
        f"Max: {volume_statistics['max']:.2f}  "
        f"Mean (row-weighted): {volume_statistics['mean']:.4f}  "
        f"Median: {volume_statistics['median']:.2f}\n"
        f"Distinct values: {volume_statistics['distinct_values']}\n\n"
    )

    report.write(
        "Volume and area by smokehouse:\n"
        + volume_by_smokehouse.to_string()
        + "\n\n"
    )

    report.write(
        f"Max unique volume values per smokehouse across batches: "
        f"{volume_unique_across_batches}\n"
        f"Max unique volume values per smokehouse across layers: "
        f"{volume_unique_across_layers}\n\n"
    )

    report.write(
        "Area-volume pairing (rows):\n"
        + area_volume_pairs.to_string(index=False)
        + "\n"
        f"Area and volume are one-to-one aligned: "
        f"{area_volume_perfectly_aligned}\n\n"
    )

    report.write(
        "Row-level Pearson correlations with volume:\n"
    )

    for name, value in volume_correlations.items():
        report.write(
            f"  {name}: {value:.6f}\n"
        )

    report.write(
        "\nVolume limitations:\n"
        "- Only two smokehouses exist, so there are only TWO "
        "independent volume values (33.08 and 39.60 m3). Repeated "
        "rows are not independent volume measurements.\n"
        "- Volume and Layer_Area_m2 are each fully determined by "
        "Smokehouse_ID (|r| = 1.0 with the SH02 indicator). They "
        "encode the same two-group distinction.\n"
        "- Correlations between volume and Number_of_Sheets, "
        "temperature, humidity or drying time only reflect "
        "differences between SH01 and SH02. They do NOT show that "
        "volume independently affects drying duration or fire "
        "risk, and no claim is made that volume improves model "
        "accuracy.\n"
        "- Volume values come from an assumed gable-roof "
        "dimensional scenario and are not physically verified.\n\n"
    )

    report.write(
        "FIRE-RISK CLASS DISTRIBUTION\n"
        "----------------------------\n"
    )

    report.write(
        "Row-level labels represent the latest hourly "
        "assessment carried across 10-minute sensor rows. "
        "Therefore, the unique hourly assessment distribution "
        "is the more appropriate description of independent "
        "keeper/expert ground-truth events.\n\n"
    )

    report.write(
        fire_assessment_summary
        .round(6)
        .to_string(
            index=False
        )
    )

    report.write(
        "\n\n"
    )

    report.write(
        "FIRE-RISK ENVIRONMENTAL SUMMARY\n"
        "-------------------------------\n"
    )

    report.write(
        fire_assessment_environment
        .round(6)
        .to_string(
            index=False
        )
    )

    report.write(
        "\n\n"
    )

    report.write(
        "EDA INTERPRETATION NOTES\n"
        "------------------------\n"
    )

    report.write(
        "- L1 is generally warmer and less humid than L2/L3, "
        "while L3 shows the longest average sequence-level "
        "drying duration.\n"
    )

    report.write(
        "- Across the 36 sequences, higher mean temperature "
        "is associated with shorter total drying time, while "
        "higher mean humidity is associated with longer total "
        "drying time.\n"
    )

    report.write(
        "- Remaining_Drying_Time is strongly associated with "
        "Elapsed_Drying_Hours by construction, but elapsed "
        "time alone is not treated as sufficient evidence of "
        "final model performance.\n"
    )

    report.write(
        "- Fire_Risk_Label is strongly imbalanced. Accuracy "
        "alone will therefore be unsuitable for later model "
        "evaluation.\n"
    )

    report.write(
        "- Warning and Critical assessment conditions must not "
        "be interpreted using a single temperature or humidity "
        "threshold; later temporal analysis will examine recent "
        "behavior and trends.\n"
    )

    report.write(
        "- Actual_Total_Drying_Time is inspected descriptively "
        "only and remains excluded from deployed predictors.\n"
    )

    report.write(
        "- Stage 06 will analyze time dependence, layer-wise "
        "trajectories and temporal behavior. No rolling or lag "
        "features are created in Stage 05.\n\n"
    )

    report.write(
        "FIGURES\n"
        "-------\n"
    )

    for filename in sorted(
        path.name
        for path in FIGURE_DIR.glob(
            "*.png"
        )
    ):
        report.write(
            f"- {filename}\n"
        )

    report.write(
        "\nPASS / FAIL CHECKS\n"
        "------------------\n"
    )

    report.write(
        checks_df
        .to_string(
            index=False
        )
    )

    report.write(
        "\n\n"
    )

    report.write(
        "EXTERNAL CONTEXT: RAIN CONDITION AND MONTH\n"
        "------------------------------------------\n"
        "Rain_Condition is a GENERATED climatological reconstruction "
        "(Stage 00), not a field measurement. Associations below are "
        "descriptive only and are properties of that reconstruction.\n\n"
        + rain_relationships.to_string(index=False)
        + "\n\nCorrelation of rain level (0-3) with:\n"
        + "\n".join(
            f"  {name}: {value:.4f}"
            for name, value in rain_correlations.items()
        )
        + "\n\nMonth of the year (derived from Timestamp):\n"
        + month_relationships.to_string(index=False)
        + f"\n\nMonths present: {month_coverage}. The month effect "
        "cannot be estimated for months outside this range, and month "
        "is confounded with batch order in this dataset.\n\n"
    )

    report.write(
        f"STAGE 05 STATUS: "
        f"{overall_status}\n"
    )


# ============================================================
# 22. COMPLETE
# ============================================================

print(
    "\n"
    + "=" * 78
)

print(
    f"STAGE 05 EXPLORATORY DATA ANALYSIS: "
    f"{overall_status}"
)

print(
    "=" * 78
)

print(
    f"\nReports saved in:\n"
    f"{REPORT_DIR}"
)

print(
    f"\nFigures saved in:\n"
    f"{FIGURE_DIR}"
)

print(
    "\nNo dataset was modified."
)

if overall_status != "PASS":
    raise RuntimeError(
        "Stage 05 EDA failed. "
        "Review 05_eda_report.txt before continuing."
    )
