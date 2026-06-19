# -*- coding: utf-8 -*-
"""
01_build_sample_level_dataset.py

Purpose:
Convert raw hematology laboratory rows into sample/tube-level scheduling jobs
for the ESI-HH / ESWA expert dispatching paper.

Key rule:
One scheduling job = one unique (ORNEKNO, TUP_ADI)
Raw rows are test/parameter rows, not scheduling jobs.
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 0. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "raw" / "data.xlsx"

OUT_DIR = ROOT / "outputs" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_SAMPLE_PARQUET = OUT_DIR / "sample_level_jobs.parquet"
OUT_SAMPLE_CSV = OUT_DIR / "sample_level_jobs.csv"
OUT_QUALITY = OUT_DIR / "data_quality_report.csv"
OUT_TAT = OUT_DIR / "tat_distribution_by_priority.csv"
OUT_DEVICE = OUT_DIR / "device_distribution.csv"
OUT_ROWCOUNT = OUT_DIR / "job_row_count_distribution.csv"


# ============================================================
# 1. CONFIG
# ============================================================

DATE_COLS = [
    "KAN_ALMA_TARIHI",
    "LAB_KABUL_TARIHI",
    "CALISMA_TARIHI",
    "UZMAN_ONAY_TARIHI",
]

REQUIRED_COLS = [
    "ORNEKNO",
    "TUP_ADI",
    "LAB_KABUL_TARIHI",
    "CALISMA_TARIHI",
    "UZMAN_ONAY_TARIHI",
    "CIHAZ",
    "ACIL",
    "YATAN",
    "REDEDILDI",
]

OPTIONAL_COLS = [
    "KAN_ALMA_TARIHI",
    "TEST_ADI",
    "SERVIS_POL",
    "UNITE_ADI",
]

PRIORITY_WEIGHTS_MAIN = {
    "STAT": 50,
    "inpatient": 10,
    "routine": 1,
}

DUE_ALLOWANCE_MIN_BASE = {
    "STAT": 60,
    "inpatient": 240,
    "routine": 1440,
}


# ============================================================
# 2. HELPERS
# ============================================================

def mode_or_first(series):
    """Return mode if available, otherwise first non-null value."""
    s = series.dropna()
    if s.empty:
        return np.nan
    modes = s.mode()
    if len(modes) > 0:
        return modes.iloc[0]
    return s.iloc[0]


def unique_join(series):
    """Join unique non-null values as a pipe-separated string."""
    vals = (
        series.dropna()
        .astype(str)
        .str.strip()
    )
    vals = sorted([v for v in vals.unique() if v and v.lower() != "nan"])
    return " | ".join(vals)


def unique_count(series):
    return series.dropna().nunique()


def normalize_eh(x):
    """Normalize E/H style fields."""
    if pd.isna(x):
        return np.nan
    x = str(x).strip().upper()
    if x in ["E", "EVET", "YES", "Y", "1", "TRUE"]:
        return "E"
    if x in ["H", "HAYIR", "NO", "N", "0", "FALSE"]:
        return "H"
    return x


def assign_priority(acil, yatan):
    """
    Priority rule:
    ACIL = E -> STAT
    ACIL = H and YATAN = E -> inpatient
    otherwise -> routine
    """
    acil = normalize_eh(acil)
    yatan = normalize_eh(yatan)

    if acil == "E":
        return "STAT"
    if yatan == "E":
        return "inpatient"
    return "routine"


def safe_duration_minutes(end, start):
    """Return duration in minutes."""
    return (end - start).dt.total_seconds() / 60.0


def percentile_table(df, group_col, value_cols):
    """Compute percentile table by group."""
    percentiles = [0.50, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]
    records = []

    for group_value, g in df.groupby(group_col, dropna=False):
        row = {group_col: group_value, "n": len(g)}
        for col in value_cols:
            valid = g[col].dropna()
            row[f"{col}_valid_n"] = len(valid)
            if len(valid) == 0:
                for p in percentiles:
                    row[f"{col}_p{int(p*100)}"] = np.nan
            else:
                for p in percentiles:
                    row[f"{col}_p{int(p*100)}"] = valid.quantile(p)
        records.append(row)

    return pd.DataFrame(records)


# ============================================================
# 3. LOAD DATA
# ============================================================

print(f"Reading: {INPUT_FILE}")
df = pd.read_excel(INPUT_FILE)

print(f"Raw shape: {df.shape}")

# Basic column cleanup
df.columns = [str(c).strip() for c in df.columns]

missing_required = [c for c in REQUIRED_COLS if c not in df.columns]
if missing_required:
    raise ValueError(f"Missing required columns: {missing_required}")

# Parse dates
for col in DATE_COLS:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")


# Normalize core categorical fields
for col in ["ACIL", "YATAN", "REDEDILDI"]:
    if col in df.columns:
        df[col] = df[col].apply(normalize_eh)

# TUP_ADI missing protection
df["TUP_ADI"] = df["TUP_ADI"].fillna("UNKNOWN_TUBE").astype(str).str.strip()

# ORNEKNO string protection
df["ORNEKNO"] = df["ORNEKNO"].astype(str).str.strip()

# Job id
df["job_id"] = df["ORNEKNO"] + "__" + df["TUP_ADI"]


# ============================================================
# 4. RAW DATA QUALITY BEFORE AGGREGATION
# ============================================================

raw_row_count = len(df)
unique_ornekno = df["ORNEKNO"].nunique()
unique_job_id = df["job_id"].nunique()

raw_rejected_rows = (df["REDEDILDI"] == "E").sum()
raw_missing_lab_accept = df["LAB_KABUL_TARIHI"].isna().sum()
raw_missing_completion = df["CALISMA_TARIHI"].isna().sum()

print("Raw rows:", raw_row_count)
print("Unique ORNEKNO:", unique_ornekno)
print("Unique job_id:", unique_job_id)


# ============================================================
# 5. AGGREGATE TO SAMPLE/TUBE LEVEL
# ============================================================

agg_dict = {
    "ORNEKNO": "first",
    "TUP_ADI": "first",
    "LAB_KABUL_TARIHI": "min",
    "CALISMA_TARIHI": "max",
    "UZMAN_ONAY_TARIHI": "max",
    "CIHAZ": mode_or_first,
    "ACIL": mode_or_first,
    "YATAN": mode_or_first,
    "REDEDILDI": mode_or_first,
}

if "KAN_ALMA_TARIHI" in df.columns:
    agg_dict["KAN_ALMA_TARIHI"] = "min"

if "TEST_ADI" in df.columns:
    agg_dict["TEST_ADI"] = unique_join

if "SERVIS_POL" in df.columns:
    agg_dict["SERVIS_POL"] = mode_or_first

if "UNITE_ADI" in df.columns:
    agg_dict["UNITE_ADI"] = mode_or_first

jobs = (
    df.groupby("job_id", as_index=False)
    .agg(agg_dict)
)

# Add row counts and unique counts
row_count = df.groupby("job_id").size().rename("row_count").reset_index()
jobs = jobs.merge(row_count, on="job_id", how="left")

if "TEST_ADI" in df.columns:
    n_tests = df.groupby("job_id")["TEST_ADI"].apply(unique_count).rename("n_tests").reset_index()
    jobs = jobs.merge(n_tests, on="job_id", how="left")
else:
    jobs["n_tests"] = np.nan

device_set = df.groupby("job_id")["CIHAZ"].apply(unique_join).rename("device_set").reset_index()
jobs = jobs.merge(device_set, on="job_id", how="left")

n_devices = df.groupby("job_id")["CIHAZ"].apply(unique_count).rename("n_devices").reset_index()
jobs = jobs.merge(n_devices, on="job_id", how="left")


# Rename to clean model names
rename_map = {
    "ORNEKNO": "ornekno",
    "TUP_ADI": "tup_adi",
    "LAB_KABUL_TARIHI": "release_time",
    "CALISMA_TARIHI": "completion_time",
    "UZMAN_ONAY_TARIHI": "approval_time",
    "KAN_ALMA_TARIHI": "collection_time",
    "CIHAZ": "observed_device",
    "ACIL": "acil",
    "YATAN": "yatan",
    "REDEDILDI": "rejected",
    "TEST_ADI": "test_list",
    "SERVIS_POL": "service",
    "UNITE_ADI": "unit",
}

jobs = jobs.rename(columns={k: v for k, v in rename_map.items() if k in jobs.columns})


# ============================================================
# 6. PRIORITY, DURATION, DUE DATE
# ============================================================

jobs["priority_class"] = jobs.apply(
    lambda r: assign_priority(r.get("acil"), r.get("yatan")),
    axis=1
)

jobs["priority_weight_main"] = jobs["priority_class"].map(PRIORITY_WEIGHTS_MAIN)

# Duration metrics
jobs["tat_lab_to_completion_min"] = (
    (jobs["completion_time"] - jobs["release_time"]).dt.total_seconds() / 60.0
)

jobs["tat_lab_to_approval_min"] = (
    (jobs["approval_time"] - jobs["release_time"]).dt.total_seconds() / 60.0
)

if "collection_time" in jobs.columns:
    jobs["tat_collection_to_lab_min"] = (
        (jobs["release_time"] - jobs["collection_time"]).dt.total_seconds() / 60.0
    )
else:
    jobs["tat_collection_to_lab_min"] = np.nan

# Main due allowance
jobs["due_allowance_min_base"] = jobs["priority_class"].map(DUE_ALLOWANCE_MIN_BASE)
jobs["due_time_base"] = jobs["release_time"] + pd.to_timedelta(
    jobs["due_allowance_min_base"], unit="m"
)


# ============================================================
# 7. CLEAN MAIN SCHEDULING JOBS
# ============================================================

jobs["is_rejected"] = jobs["rejected"].eq("E")

jobs["has_missing_release"] = jobs["release_time"].isna()
jobs["has_missing_completion"] = jobs["completion_time"].isna()

jobs["has_negative_completion_duration"] = jobs["tat_lab_to_completion_min"] < 0
jobs["has_zero_completion_duration"] = jobs["tat_lab_to_completion_min"] == 0

jobs["valid_for_scheduling"] = (
    (~jobs["is_rejected"])
    & (~jobs["has_missing_release"])
    & (~jobs["has_missing_completion"])
    & (~jobs["has_negative_completion_duration"])
)

# Processing-time proxy
valid_duration = jobs.loc[jobs["valid_for_scheduling"], "tat_lab_to_completion_min"].dropna()

p01 = valid_duration.quantile(0.01)
p99 = valid_duration.quantile(0.99)

jobs["duration_clipped_min"] = jobs["tat_lab_to_completion_min"].clip(lower=p01, upper=p99)

# Median proxy by tube + device + priority
group_cols = ["tup_adi", "observed_device", "priority_class"]
median_proxy = (
    jobs.loc[jobs["valid_for_scheduling"]]
    .groupby(group_cols)["duration_clipped_min"]
    .median()
    .rename("processing_time_proxy_min")
    .reset_index()
)

jobs = jobs.merge(median_proxy, on=group_cols, how="left")

# Fallback median by tube + device
fallback_proxy = (
    jobs.loc[jobs["valid_for_scheduling"]]
    .groupby(["tup_adi", "observed_device"])["duration_clipped_min"]
    .median()
    .rename("processing_time_proxy_fallback_min")
    .reset_index()
)

jobs = jobs.merge(fallback_proxy, on=["tup_adi", "observed_device"], how="left")

jobs["processing_time_proxy_min"] = jobs["processing_time_proxy_min"].fillna(
    jobs["processing_time_proxy_fallback_min"]
)

global_median = valid_duration.median()
jobs["processing_time_proxy_min"] = jobs["processing_time_proxy_min"].fillna(global_median)

jobs["processing_time_proxy_sec"] = (jobs["processing_time_proxy_min"] * 60).round().astype("Int64")

# Compatible machines
machine_set = sorted([
    str(x) for x in jobs["observed_device"].dropna().unique()
    if str(x).startswith("BC6800")
])

jobs["compatible_machines"] = " | ".join(machine_set)


# ============================================================
# 8. REPORTS
# ============================================================

# Row count distribution
row_count_dist = (
    jobs["row_count"]
    .value_counts()
    .sort_index()
    .reset_index()
)
row_count_dist.columns = ["row_count_per_job", "n_jobs"]
row_count_dist.to_csv(OUT_ROWCOUNT, index=False, encoding="utf-8-sig")

# Device distribution
device_dist = (
    jobs["observed_device"]
    .value_counts(dropna=False)
    .reset_index()
)
device_dist.columns = ["observed_device", "n_jobs"]
device_dist.to_csv(OUT_DEVICE, index=False, encoding="utf-8-sig")

# TAT distribution
tat_cols = [
    "tat_lab_to_completion_min",
    "tat_lab_to_approval_min",
    "tat_collection_to_lab_min",
]
tat_report = percentile_table(
    jobs.loc[jobs["valid_for_scheduling"]],
    "priority_class",
    tat_cols
)
tat_report.to_csv(OUT_TAT, index=False, encoding="utf-8-sig")

# Data quality report
quality_records = []

def add_quality(metric, value):
    quality_records.append({"metric": metric, "value": value})

add_quality("raw_row_count", raw_row_count)
add_quality("unique_ornekno", unique_ornekno)
add_quality("unique_job_id_ornekno_tup", unique_job_id)
add_quality("raw_rejected_rows", raw_rejected_rows)
add_quality("raw_missing_lab_accept", raw_missing_lab_accept)
add_quality("raw_missing_completion", raw_missing_completion)

add_quality("sample_level_jobs_total", len(jobs))
add_quality("sample_level_jobs_valid_for_scheduling", int(jobs["valid_for_scheduling"].sum()))
add_quality("sample_level_jobs_rejected", int(jobs["is_rejected"].sum()))
add_quality("sample_level_missing_release", int(jobs["has_missing_release"].sum()))
add_quality("sample_level_missing_completion", int(jobs["has_missing_completion"].sum()))
add_quality("sample_level_negative_completion_duration", int(jobs["has_negative_completion_duration"].sum()))
add_quality("sample_level_zero_completion_duration", int(jobs["has_zero_completion_duration"].sum()))
add_quality("sample_level_multi_device_jobs", int((jobs["n_devices"] > 1).sum()))

# Priority distribution
for cls, n in jobs["priority_class"].value_counts(dropna=False).items():
    add_quality(f"priority_count_{cls}", int(n))

# Main machine set
add_quality("machine_set", " | ".join(machine_set))
add_quality("duration_clip_p01_min", float(p01))
add_quality("duration_clip_p99_min", float(p99))
add_quality("global_duration_median_min", float(global_median))

quality_df = pd.DataFrame(quality_records)
quality_df.to_csv(OUT_QUALITY, index=False, encoding="utf-8-sig")


# ============================================================
# 9. SAVE SAMPLE-LEVEL DATASET
# ============================================================

jobs.to_parquet(OUT_SAMPLE_PARQUET, index=False)
jobs.to_csv(OUT_SAMPLE_CSV, index=False, encoding="utf-8-sig")

print("Saved:")
print(OUT_SAMPLE_PARQUET)
print(OUT_SAMPLE_CSV)
print(OUT_QUALITY)
print(OUT_TAT)
print(OUT_DEVICE)
print(OUT_ROWCOUNT)

print("\nDone.")