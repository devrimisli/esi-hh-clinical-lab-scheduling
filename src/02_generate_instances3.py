# -*- coding: utf-8 -*-
"""
02_generate_instances.py

ESI-HH / ESWA instance generator - v3

Purpose:
Generate quality-controlled scheduling instances from sample-level laboratory jobs.

Core rule:
One scheduling job = one unique (ORNEKNO, TUP_ADI)

v3 improvements:
- Adds capacity-stress regimes.
- Uses C3_OBSERVED and C2_REDUCED analyzer settings.
- Replaces simple BASE/MODERATE/HARD/SEVERE scenarios with evaluation regimes:
    OBSERVED
    MODERATE_STRESS
    CAPACITY_STRESS
    HARD_STRESS
    SEVERE_STRESS
- Keeps priority-sensitive window quality control.
- Enforces minimum STAT representation.
- Enforces minimum base-window release span.
- Avoids extremely STAT-heavy windows.
- Adds window_quality_report.csv.
- Adds arrival pressure and due-date tightness metrics.
"""

from pathlib import Path
import json
import random
from typing import Dict, List, Any, Tuple

import numpy as np
import pandas as pd


# ============================================================
# 0. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_JOBS = ROOT / "outputs" / "data" / "sample_level_jobs.parquet"

OUT_BASE = ROOT / "outputs" / "instances"
OUT_EXACT_TRAIN = OUT_BASE / "exact_train"
OUT_EXACT_TEST = OUT_BASE / "exact_test"
OUT_LARGE_TEST = OUT_BASE / "large_test"

for p in [OUT_EXACT_TRAIN, OUT_EXACT_TEST, OUT_LARGE_TEST]:
    p.mkdir(parents=True, exist_ok=True)

OUT_INVENTORY = OUT_BASE / "instance_inventory.csv"
OUT_SCENARIO_SUMMARY = OUT_BASE / "scenario_summary.csv"
OUT_WINDOW_QUALITY = OUT_BASE / "window_quality_report.csv"


# ============================================================
# 1. CONFIG
# ============================================================

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

FULL_MACHINE_SET = ["BC6800", "BC6800_2", "BC6800_3"]

CAPACITY_REGIMES = {
    "C3_OBSERVED": ["BC6800", "BC6800_2", "BC6800_3"],
    "C2_REDUCED": ["BC6800", "BC6800_2"],
}

PRIORITY_WEIGHTS_ROBUSTNESS = {
    "MILD": {
        "STAT": 10,
        "inpatient": 3,
        "routine": 1,
    },
    "MAIN": {
        "STAT": 50,
        "inpatient": 10,
        "routine": 1,
    },
    "STRONG": {
        "STAT": 100,
        "inpatient": 10,
        "routine": 1,
    },
}

# Main ESWA evaluation regimes.
# Rationale:
# The observed system has sufficient analyzer capacity, so capacity-stress regimes
# simulate analyzer downtime, maintenance, or temporary operational unavailability.
EVALUATION_REGIMES = {
    "OBSERVED": {
        "capacity_regime": "C3_OBSERVED",
        "release_compression": 1.00,
        "due_allowances": {
            "STAT": 60,
            "inpatient": 90,
            "routine": 120,
        },
    },
    "MODERATE_STRESS": {
        "capacity_regime": "C3_OBSERVED",
        "release_compression": 0.85,
        "due_allowances": {
            "STAT": 45,
            "inpatient": 75,
            "routine": 105,
        },
    },
    "CAPACITY_STRESS": {
        "capacity_regime": "C2_REDUCED",
        "release_compression": 1.00,
        "due_allowances": {
            "STAT": 60,
            "inpatient": 90,
            "routine": 120,
        },
    },
    "HARD_STRESS": {
        "capacity_regime": "C2_REDUCED",
        "release_compression": 0.70,
        "due_allowances": {
            "STAT": 30,
            "inpatient": 60,
            "routine": 90,
        },
    },
    "SEVERE_STRESS": {
        "capacity_regime": "C2_REDUCED",
        "release_compression": 0.55,
        "due_allowances": {
            "STAT": 20,
            "inpatient": 45,
            "routine": 75,
        },
    },
}

INSTANCE_PLAN = {
    "exact_train": {
        "sizes": [25, 50, 100],
        "n_windows_per_size": 8,
        "out_dir": OUT_EXACT_TRAIN,
    },
    "exact_test": {
        "sizes": [25, 50, 100],
        "n_windows_per_size": 6,
        "out_dir": OUT_EXACT_TEST,
    },
    "large_test": {
        "sizes": [200, 500],
        "n_windows_per_size": 8,
        "out_dir": OUT_LARGE_TEST,
    },
}

# Quality control
MAX_WINDOW_RETRY = 5000
MAX_STAT_SHARE = 0.30

MIN_STAT_BY_N = {
    25: 2,
    50: 4,
    100: 8,
    200: 15,
    500: 40,
}

MIN_RELEASE_SPAN_BY_N = {
    25: 20,
    50: 40,
    100: 80,
    200: 120,
    500: 300,
}


# ============================================================
# 2. HELPERS
# ============================================================

def safe_int(x, default=0) -> int:
    if pd.isna(x):
        return default
    return int(round(float(x)))


def min_stat_required(n: int) -> int:
    if n in MIN_STAT_BY_N:
        return MIN_STAT_BY_N[n]
    return max(1, int(round(0.08 * n)))


def min_release_span_required(n: int) -> int:
    if n in MIN_RELEASE_SPAN_BY_N:
        return MIN_RELEASE_SPAN_BY_N[n]
    return max(20, int(round(0.6 * n)))


def priority_to_due_allowance(priority_class: str, regime: str) -> int:
    return int(EVALUATION_REGIMES[regime]["due_allowances"][priority_class])


def priority_to_weight(priority_class: str, setting: str = "MAIN") -> int:
    return int(PRIORITY_WEIGHTS_ROBUSTNESS[setting][priority_class])


def make_instance_id(split: str, regime: str, n: int, window_idx: int, seed: int) -> str:
    return f"{split}__{regime}__n{n}__w{window_idx:03d}__seed{seed}"


def to_minutes_offset(series: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    return ((series - origin).dt.total_seconds() / 60.0).to_numpy()


def write_json(obj: Dict[str, Any], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def compute_priority_counts_from_df(df: pd.DataFrame) -> Dict[str, int]:
    counts = df["priority_class"].value_counts().to_dict()
    return {
        "STAT": int(counts.get("STAT", 0)),
        "inpatient": int(counts.get("inpatient", 0)),
        "routine": int(counts.get("routine", 0)),
    }


def compute_priority_counts_from_jobs(jobs: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"STAT": 0, "inpatient": 0, "routine": 0}
    for job in jobs:
        cls = job["priority_class"]
        counts[cls] = counts.get(cls, 0) + 1
    return counts


def base_window_stats(window_df: pd.DataFrame, n: int) -> Dict[str, Any]:
    priority_counts = compute_priority_counts_from_df(window_df)

    release_span = (
        (window_df["release_time"].max() - window_df["release_time"].min()).total_seconds() / 60.0
    )

    mean_p = float(window_df["processing_time_proxy_min"].mean())
    median_p = float(window_df["processing_time_proxy_min"].median())

    stat_share = priority_counts["STAT"] / max(1, n)

    min_stat = min_stat_required(n)
    min_span = min_release_span_required(n)

    return {
        "n": n,
        "n_STAT": priority_counts["STAT"],
        "n_inpatient": priority_counts["inpatient"],
        "n_routine": priority_counts["routine"],
        "stat_share": stat_share,
        "release_span_min": float(release_span),
        "mean_processing_min": mean_p,
        "median_processing_min": median_p,
        "min_stat_required": min_stat,
        "min_release_span_required": min_span,
    }


def window_quality_check(window_df: pd.DataFrame, n: int) -> Tuple[bool, str, Dict[str, Any]]:
    stats = base_window_stats(window_df, n)

    if stats["n_STAT"] < stats["min_stat_required"]:
        return False, "too_few_STAT", stats

    if stats["stat_share"] > MAX_STAT_SHARE:
        return False, "too_many_STAT", stats

    if stats["release_span_min"] < stats["min_release_span_required"]:
        return False, "release_span_too_small", stats

    if window_df["release_time"].isna().any():
        return False, "missing_release_time", stats

    if window_df["processing_time_proxy_min"].isna().any():
        return False, "missing_processing_time", stats

    if (window_df["processing_time_proxy_min"] <= 0).any():
        return False, "non_positive_processing_time", stats

    return True, "accepted", stats


def sample_quality_window(
    df: pd.DataFrame,
    n: int,
    rng: np.random.Generator,
    split: str,
    window_idx: int,
    seed: int,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Sample a contiguous release-time window satisfying:
    - minimum STAT representation
    - maximum STAT share
    - minimum release span
    """
    if len(df) < n:
        raise ValueError(f"Not enough jobs to sample n={n}. Available={len(df)}")

    max_start = len(df) - n
    attempt_logs = []

    for attempt in range(1, MAX_WINDOW_RETRY + 1):
        start = int(rng.integers(0, max_start + 1))
        window_df = df.iloc[start:start + n].copy()

        ok, reason, stats = window_quality_check(window_df, n)

        log_row = {
            "split": split,
            "window_idx": window_idx,
            "seed": seed,
            "n": n,
            "attempt": attempt,
            "start_index": start,
            "accepted": bool(ok),
            "reject_reason": reason,
        }
        log_row.update(stats)
        attempt_logs.append(log_row)

        if ok:
            return window_df, attempt_logs

    # Fallback: choose the best among attempts, but flag it.
    attempts_df = pd.DataFrame(attempt_logs)

    attempts_df["stat_shortfall"] = (
        attempts_df["min_stat_required"] - attempts_df["n_STAT"]
    ).clip(lower=0)

    attempts_df["span_shortfall"] = (
        attempts_df["min_release_span_required"] - attempts_df["release_span_min"]
    ).clip(lower=0)

    attempts_df["stat_excess"] = (
        attempts_df["stat_share"] - MAX_STAT_SHARE
    ).clip(lower=0)

    attempts_df["quality_penalty"] = (
        1000 * attempts_df["stat_shortfall"]
        + 10 * attempts_df["span_shortfall"]
        + 500 * attempts_df["stat_excess"]
    )

    best = attempts_df.sort_values("quality_penalty").iloc[0]
    best_start = int(best["start_index"])
    fallback_window = df.iloc[best_start:best_start + n].copy()

    fallback_log = dict(best)
    fallback_log["accepted"] = True
    fallback_log["reject_reason"] = "fallback_best_available"
    fallback_log["attempt"] = int(best["attempt"])
    attempt_logs.append(fallback_log)

    return fallback_window, attempt_logs


def instance_summary(instance: Dict[str, Any]) -> Dict[str, Any]:
    jobs = instance["jobs"]
    priority_counts = compute_priority_counts_from_jobs(jobs)

    release_times = [j["release_time"] for j in jobs]
    due_dates = [j["due_date"] for j in jobs]
    p_times = [j["processing_time"] for j in jobs]
    due_allowances = [j["due_allowance"] for j in jobs]

    n_jobs = len(jobs)
    n_machines = len(instance["machines"])

    release_span = max(release_times) - min(release_times) if release_times else 0
    horizon_min = max(due_dates) if due_dates else 0
    total_processing = sum(p_times)

    mean_processing = float(np.mean(p_times)) if p_times else np.nan
    median_processing = float(np.median(p_times)) if p_times else np.nan
    mean_due_allowance = float(np.mean(due_allowances)) if due_allowances else np.nan

    load_factor_proxy = total_processing / max(1, n_machines * max(1, release_span))

    arrival_pressure = (
        n_jobs * mean_processing
        / max(1, n_machines * max(release_span, mean_processing))
    )

    due_tightness = mean_due_allowance / max(1e-9, mean_processing)

    stat_share = priority_counts.get("STAT", 0) / max(1, n_jobs)

    quality_flag = "ok"
    if priority_counts.get("STAT", 0) < min_stat_required(n_jobs):
        quality_flag = "low_STAT"
    elif stat_share > MAX_STAT_SHARE:
        quality_flag = "high_STAT"
    elif release_span < min_release_span_required(n_jobs) * instance["scenario_release_compression"]:
        quality_flag = "low_release_span_after_compression"

    return {
        "instance_id": instance["instance_id"],
        "split": instance["split"],
        "scenario": instance["scenario"],
        "regime": instance["regime"],
        "capacity_regime": instance["capacity_regime"],
        "n_jobs": n_jobs,
        "n_machines": n_machines,
        "n_STAT": priority_counts.get("STAT", 0),
        "n_inpatient": priority_counts.get("inpatient", 0),
        "n_routine": priority_counts.get("routine", 0),
        "stat_share": stat_share,
        "release_span_min": release_span,
        "horizon_min": horizon_min,
        "total_processing_min": total_processing,
        "load_factor_proxy": load_factor_proxy,
        "arrival_pressure": arrival_pressure,
        "due_tightness": due_tightness,
        "mean_processing_min": mean_processing,
        "median_processing_min": median_processing,
        "mean_due_allowance_min": mean_due_allowance,
        "quality_flag": quality_flag,
    }


def build_instance_from_window(
    window_df: pd.DataFrame,
    split: str,
    regime: str,
    instance_id: str,
    seed: int,
    weight_setting: str = "MAIN",
) -> Dict[str, Any]:
    """
    Convert a sample-level job window into a scheduling instance.
    All times are integer minutes relative to the earliest release in the base window.
    """

    regime_config = EVALUATION_REGIMES[regime]
    capacity_regime = regime_config["capacity_regime"]
    machines = CAPACITY_REGIMES[capacity_regime]
    compression = regime_config["release_compression"]
    due_allowances = regime_config["due_allowances"]

    window_df = window_df.copy()
    origin = window_df["release_time"].min()

    release_offsets = to_minutes_offset(window_df["release_time"], origin)
    release_offsets = np.round(release_offsets * compression).astype(int)

    jobs = []

    for idx, row in enumerate(window_df.itertuples(index=False)):
        priority_class = getattr(row, "priority_class")

        due_allowance = priority_to_due_allowance(priority_class, regime)
        weight = priority_to_weight(priority_class, weight_setting)

        release_time = int(release_offsets[idx])

        processing_time = safe_int(getattr(row, "processing_time_proxy_min"), default=1)
        processing_time = max(1, processing_time)

        due_date = release_time + int(due_allowance)

        job = {
            "job_index": idx,
            "job_id": str(getattr(row, "job_id")),
            "ornekno": str(getattr(row, "ornekno")),
            "tup_adi": str(getattr(row, "tup_adi")),
            "priority_class": str(priority_class),
            "priority_weight": int(weight),
            "release_time": int(release_time),
            "processing_time": int(processing_time),
            "due_date": int(due_date),
            "due_allowance": int(due_allowance),
            "compatible_machines": machines,
        }

        if hasattr(row, "observed_device"):
            job["observed_device"] = str(getattr(row, "observed_device"))

        if hasattr(row, "row_count"):
            job["row_count"] = safe_int(getattr(row, "row_count"), default=0)

        if hasattr(row, "n_tests"):
            job["n_tests"] = safe_int(getattr(row, "n_tests"), default=0)

        jobs.append(job)

    instance = {
        "instance_id": instance_id,
        "split": split,
        "scenario": regime,
        "regime": regime,
        "capacity_regime": capacity_regime,
        "seed": seed,
        "weight_setting": weight_setting,
        "origin_release_time": str(origin),
        "time_unit": "minutes",
        "objective": "minimize_sum_weighted_tardiness",
        "machines": machines,
        "full_machine_set": FULL_MACHINE_SET,
        "scenario_due_allowances_min": due_allowances,
        "scenario_release_compression": compression,
        "priority_weights": PRIORITY_WEIGHTS_ROBUSTNESS[weight_setting],
        "jobs": jobs,
    }

    return instance


# ============================================================
# 3. LOAD SAMPLE-LEVEL JOBS
# ============================================================

print(f"Reading sample-level jobs: {INPUT_JOBS}")
jobs_df = pd.read_parquet(INPUT_JOBS)

required_cols = [
    "job_id",
    "ornekno",
    "tup_adi",
    "release_time",
    "completion_time",
    "priority_class",
    "processing_time_proxy_min",
    "valid_for_scheduling",
]

missing = [c for c in required_cols if c not in jobs_df.columns]
if missing:
    raise ValueError(f"Missing required columns in sample_level_jobs: {missing}")

jobs_df["release_time"] = pd.to_datetime(jobs_df["release_time"], errors="coerce")
jobs_df["completion_time"] = pd.to_datetime(jobs_df["completion_time"], errors="coerce")

valid = jobs_df[jobs_df["valid_for_scheduling"] == True].copy()

valid = valid[valid["priority_class"].isin(["STAT", "inpatient", "routine"])].copy()
valid = valid[valid["processing_time_proxy_min"].notna()].copy()
valid = valid[valid["processing_time_proxy_min"] > 0].copy()
valid = valid[valid["release_time"].notna()].copy()

valid = valid.sort_values("release_time").reset_index(drop=True)

print(f"Valid jobs available: {len(valid):,}")
print(valid["priority_class"].value_counts())


# ============================================================
# 4. CLEAN OLD JSON OUTPUTS
# ============================================================

for out_dir in [OUT_EXACT_TRAIN, OUT_EXACT_TEST, OUT_LARGE_TEST]:
    for old_file in out_dir.glob("*.json"):
        old_file.unlink()

print("Old instance JSON files removed.")


# ============================================================
# 5. GENERATE INSTANCES
# ============================================================

inventory_rows = []
scenario_rows = []
window_quality_rows = []

global_window_counter = 0

for split, plan in INSTANCE_PLAN.items():
    sizes = plan["sizes"]
    n_windows_per_size = plan["n_windows_per_size"]
    out_dir = plan["out_dir"]

    for n in sizes:
        for window_idx in range(n_windows_per_size):
            seed = RANDOM_SEED + global_window_counter
            rng = np.random.default_rng(seed)

            base_window, attempt_logs = sample_quality_window(
                df=valid,
                n=n,
                rng=rng,
                split=split,
                window_idx=window_idx,
                seed=seed,
            )

            attempts_df = pd.DataFrame(attempt_logs)
            accepted_logs = attempts_df[attempts_df["accepted"] == True].tail(1)

            reject_summary = (
                attempts_df[attempts_df["accepted"] == False]
                .groupby("reject_reason")
                .size()
                .reset_index(name="n_rejected_attempts")
            )

            selected_stats = base_window_stats(base_window, n)

            selected_log = {
                "split": split,
                "window_idx": window_idx,
                "seed": seed,
                "n": n,
                "selected": True,
                "n_attempts": len(attempt_logs),
                "selected_reason": (
                    accepted_logs["reject_reason"].iloc[0]
                    if len(accepted_logs) > 0 else "unknown"
                ),
            }
            selected_log.update(selected_stats)

            for _, rr in reject_summary.iterrows():
                selected_log[f"rejected_{rr['reject_reason']}"] = int(rr["n_rejected_attempts"])

            window_quality_rows.append(selected_log)

            for regime in EVALUATION_REGIMES.keys():
                regime_config = EVALUATION_REGIMES[regime]
                capacity_regime = regime_config["capacity_regime"]
                machines = CAPACITY_REGIMES[capacity_regime]

                instance_id = make_instance_id(
                    split=split,
                    regime=regime,
                    n=n,
                    window_idx=window_idx,
                    seed=seed,
                )

                instance = build_instance_from_window(
                    window_df=base_window,
                    split=split,
                    regime=regime,
                    instance_id=instance_id,
                    seed=seed,
                    weight_setting="MAIN",
                )

                out_path = out_dir / f"{instance_id}.json"
                write_json(instance, out_path)

                summary = instance_summary(instance)
                summary["path"] = str(out_path)
                summary["weight_setting"] = "MAIN"
                summary["base_min_stat_required"] = min_stat_required(n)
                summary["base_min_release_span_required"] = min_release_span_required(n)
                inventory_rows.append(summary)

                scenario_rows.append({
                    "split": split,
                    "scenario": regime,
                    "regime": regime,
                    "capacity_regime": capacity_regime,
                    "n_machines": len(machines),
                    "n": n,
                    "window_idx": window_idx,
                    "seed": seed,
                    "due_STAT": regime_config["due_allowances"]["STAT"],
                    "due_inpatient": regime_config["due_allowances"]["inpatient"],
                    "due_routine": regime_config["due_allowances"]["routine"],
                    "release_compression": regime_config["release_compression"],
                    "instance_id": instance_id,
                })

            global_window_counter += 1


# ============================================================
# 6. SAVE INVENTORY AND REPORTS
# ============================================================

inventory_df = pd.DataFrame(inventory_rows)
scenario_df = pd.DataFrame(scenario_rows)
window_quality_df = pd.DataFrame(window_quality_rows)

inventory_df.to_csv(OUT_INVENTORY, index=False, encoding="utf-8-sig")
scenario_df.to_csv(OUT_SCENARIO_SUMMARY, index=False, encoding="utf-8-sig")
window_quality_df.to_csv(OUT_WINDOW_QUALITY, index=False, encoding="utf-8-sig")

print("\nGenerated instances:")
print(inventory_df.groupby(["split", "scenario", "n_jobs"]).size())

print("\nCapacity regimes:")
print(inventory_df.groupby(["scenario", "capacity_regime", "n_machines"]).size())

print("\nQuality flags:")
print(inventory_df["quality_flag"].value_counts(dropna=False))

print("\nSTAT min by split/n:")
print(
    inventory_df
    .groupby(["split", "n_jobs"])["n_STAT"]
    .agg(["min", "mean", "max"])
)

print("\nRelease span by split/n/scenario:")
print(
    inventory_df
    .groupby(["split", "n_jobs", "scenario"])["release_span_min"]
    .agg(["min", "mean", "max"])
)

print("\nArrival pressure by scenario:")
print(
    inventory_df
    .groupby(["scenario", "capacity_regime", "n_machines"])["arrival_pressure"]
    .agg(["min", "mean", "max"])
)

print("\nDue tightness by scenario:")
print(
    inventory_df
    .groupby(["scenario"])["due_tightness"]
    .agg(["min", "mean", "max"])
)

print("\nSaved:")
print(OUT_INVENTORY)
print(OUT_SCENARIO_SUMMARY)
print(OUT_WINDOW_QUALITY)

print("\nDone.")