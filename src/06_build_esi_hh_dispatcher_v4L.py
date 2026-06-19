# -*- coding: utf-8 -*-
"""
06_build_esi_hh_dispatcher_v4L.py

ESI-HH / ESWA interpretable expert dispatcher - v4L logger-only final method.

v4L = v3 STAT safety + lookahead reservation
      + decision-level logger
      + per-decision ADT measurement
      + score decomposition JSON
      + explanation facility JSONL
      + S5 repair-trigger trace logging
      WITHOUT aggressive local repair override

Outputs:
outputs/esi_hh_v4/
    esi_hh_v4_solution_jobs.csv
    esi_hh_v4_solution_summary.csv
    esi_hh_v4_dispatch_log.jsonl
    esi_hh_v4_repair_log.jsonl
    esi_hh_v4_dispatch_alarm_report.txt

Important:
This is not a black-box RL policy.
This is the final logger-only interpretable expert inference engine. S5 is retained as a repair-trigger / explanation signal; aggressive repair is evaluated separately as v4R ablation.
"""

from pathlib import Path
import json
import time
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import pandas as pd


# ============================================================
# 0. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INSTANCE_DIRS = {
    "exact_train": ROOT / "outputs" / "instances" / "exact_train",
    "exact_test": ROOT / "outputs" / "instances" / "exact_test",
    "large_test": ROOT / "outputs" / "instances" / "large_test",
}

OUT_DIR = ROOT / "outputs" / "esi_hh_v4L"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_JOBS = OUT_DIR / "esi_hh_v4L_solution_jobs.csv"
OUT_SUMMARY = OUT_DIR / "esi_hh_v4L_solution_summary.csv"
OUT_DISPATCH_LOG = OUT_DIR / "esi_hh_v4L_dispatch_log.jsonl"
OUT_REPAIR_LOG = OUT_DIR / "esi_hh_v4L_repair_trigger_log.jsonl"
OUT_ALARM = OUT_DIR / "esi_hh_v4L_dispatch_alarm_report.txt"


# ============================================================
# 1. CONFIG
# ============================================================

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

OVERWRITE_OUTPUTS = True
MAX_INSTANCES_PER_SPLIT_SCENARIO_N = None

# Pattern thresholds, consistent with 05_extract_expert_patterns.py v4
THETA_1 = 1.5
THETA_2 = 1.5
THETA_3 = 1.25
THETA_4 = 0.5
THETA_5 = 2.0

# STAT safety
STAT_URGENT_THETA = 2.0
STAT_LOOKAHEAD_MULTIPLIER = 1.0

HIGH_PRIORITY_CLASSES = {"STAT"}
HIGH_PRIORITY_WEIGHT_QUANTILE = 0.80

EPS = 1e-9

# Local repair is disabled in v4L.
# S5 remains a repair-trigger / explanation signal.
# The aggressive real-repair variant is v4R.
ENABLE_S5_LOCAL_REPAIR = False
REPAIR_TOP_L = 5

# A repair is accepted only if it preserves STAT safety and improves this
# projected local cost by at least this margin.
REPAIR_MIN_DELTA = 1e-9

# Score weights
SCORE_WEIGHTS = {
    "S1": 3500.0,
    "S2_due_risk": 900.0,
    "S2_containment": 120.0,
    "S3": 120.0,
    "S4": 2500.0,
    "S5": 180.0,
    "priority": 120.0,
    "stat_bonus": 5000.0,
    "urgent_stat_bonus": 8000.0,
    "tardiness_risk": 8.0,
    "slack_urgency": 25.0,
    "fifo": 0.02,
    "edd": 0.10,
}

CLASS_TARDINESS_FACTOR = {
    "STAT": 1.00,
    "inpatient": 0.35,
    "routine": 0.12,
}


# ============================================================
# 2. JSON HELPERS
# ============================================================

def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if pd.isna(obj):
        return None
    return str(obj)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=json_default))
            f.write("\n")


def json_dumps_safe(x):
    return json.dumps(x, ensure_ascii=False, default=json_default)


# ============================================================
# 3. BASIC HELPERS
# ============================================================

def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_div(a, b):
    if b is None or b == 0:
        return np.nan
    return a / b


def parse_instance_key(path: Path) -> Tuple[str, str, int]:
    stem = path.stem
    parts = stem.split("__")

    split = path.parent.name
    scenario = parts[1]

    n_part = [p for p in parts if p.startswith("n")][0]
    n = int(n_part.replace("n", ""))

    return split, scenario, n


def collect_instance_files() -> List[Path]:
    files = []

    for split, d in INSTANCE_DIRS.items():
        if not d.exists():
            print(f"WARNING: missing instance directory: {d}")
            continue

        split_files = sorted(d.glob("*.json"))
        print(f"{split}: {len(split_files)} json files")

        if MAX_INSTANCES_PER_SPLIT_SCENARIO_N is None:
            files.extend(split_files)
        else:
            groups = {}

            for path in split_files:
                split_name, scenario, n = parse_instance_key(path)
                key = (split_name, scenario, n)
                groups.setdefault(key, []).append(path)

            selected = []

            for key, group_files in groups.items():
                group_files = sorted(group_files)
                selected.extend(group_files[:MAX_INSTANCES_PER_SPLIT_SCENARIO_N])

            print(
                f"{split}: selected {len(selected)} files "
                f"with max_per_group={MAX_INSTANCES_PER_SPLIT_SCENARIO_N}"
            )

            files.extend(selected)

    return sorted(files)


def job_to_row(job: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "job_index": int(job["job_index"]),
        "job_id": str(job["job_id"]),
        "ornekno": str(job.get("ornekno", "")),
        "tup_adi": str(job.get("tup_adi", "")),
        "priority_class": str(job["priority_class"]),
        "priority_weight": float(job["priority_weight"]),
        "release_time": float(job["release_time"]),
        "processing_time": float(job["processing_time"]),
        "due_date": float(job["due_date"]),
        "due_allowance": float(job.get("due_allowance", np.nan)),
        "compatible_machines": job.get("compatible_machines", []),
        "observed_device": job.get("observed_device", ""),
        "row_count": job.get("row_count", np.nan),
        "n_tests": job.get("n_tests", np.nan),
    }


def compatible_machine_list(job_row: Dict[str, Any], machines: List[str]) -> List[str]:
    cm = job_row.get("compatible_machines", machines)

    if isinstance(cm, list):
        compatible = cm
    else:
        compatible = [x.strip() for x in str(cm).split("|") if x.strip()]

    compatible = [m for m in compatible if m in machines]

    if not compatible:
        compatible = machines

    return compatible


def compute_slack(job_row: Dict[str, Any], t: float) -> float:
    return float(job_row["due_date"] - t - job_row["processing_time"])


def is_stat(job_row: Dict[str, Any]) -> bool:
    return str(job_row["priority_class"]) == "STAT"


def is_high_priority(job_row: Dict[str, Any], w_high: float) -> bool:
    if str(job_row["priority_class"]) in HIGH_PRIORITY_CLASSES:
        return True

    if float(job_row["priority_weight"]) >= float(w_high):
        return True

    return False


def class_tardiness_factor(job_row: Dict[str, Any]) -> float:
    return float(
        CLASS_TARDINESS_FACTOR.get(
            str(job_row["priority_class"]),
            0.20,
        )
    )


def active_pattern_list(features: Dict[str, Any]) -> List[str]:
    active = []

    if features.get("S1_priority_slack_protection", 0) == 1:
        active.append("S1")
    if features.get("S2_lookahead_tardiness_avoidance", 0) == 1:
        active.append("S2")
    if features.get("S3_congestion_aware_assignment", 0) == 1:
        active.append("S3")
    if features.get("S4_slack_sacrifice_prevention", 0) == 1:
        active.append("S4")
    if features.get("S5_burst_window_family_repair", 0) == 1:
        active.append("S5")

    return active


# ============================================================
# 4. LIVE STATE HELPERS
# ============================================================

def released_queue(
    unscheduled: Dict[int, Dict[str, Any]],
    t: float,
) -> List[Dict[str, Any]]:
    return [
        job for job in unscheduled.values()
        if float(job["release_time"]) <= t
    ]


def next_release_time(unscheduled: Dict[int, Dict[str, Any]]) -> float:
    if not unscheduled:
        return np.inf

    return min(float(job["release_time"]) for job in unscheduled.values())


def next_stat_release_time(
    unscheduled: Dict[int, Dict[str, Any]],
    t: float,
) -> float:
    future_stats = [
        float(job["release_time"])
        for job in unscheduled.values()
        if is_stat(job) and float(job["release_time"]) > t
    ]

    if not future_stats:
        return np.inf

    return min(future_stats)


def machine_loads_at_time(
    scheduled_rows: List[Dict[str, Any]],
    machines: List[str],
    t: float,
) -> Dict[str, float]:
    loads = {m: 0.0 for m in machines}

    for row in scheduled_rows:
        m = row["assigned_machine"]

        if row["start_time"] < t and row["completion_time"] > t:
            loads[m] += float(row["completion_time"] - t)

    return loads


def selected_machine_is_least_loaded(
    loads: Dict[str, float],
    selected_machine: str,
    compatible_machines: List[str],
) -> bool:
    compatible = [m for m in compatible_machines if m in loads]

    if not compatible:
        compatible = list(loads.keys())

    if not compatible:
        return False

    selected_load = loads.get(selected_machine, np.inf)
    min_load = min(loads[m] for m in compatible)

    return selected_load <= min_load + EPS


# ============================================================
# 5. STAT SAFETY + LOOKAHEAD GUARD
# ============================================================

def apply_stat_safety_guard(
    queue: List[Dict[str, Any]],
    unscheduled: Dict[int, Dict[str, Any]],
    t: float,
    pbar: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:

    stat_jobs = [j for j in queue if is_stat(j)]

    urgent_stat_jobs = [
        j for j in stat_jobs
        if compute_slack(j, t) <= STAT_URGENT_THETA * pbar
    ]

    lookahead_window = STAT_LOOKAHEAD_MULTIPLIER * pbar

    if urgent_stat_jobs:
        return urgent_stat_jobs, {
            "stat_guard_active": 1,
            "stat_guard_reason": "URGENT_STAT_ONLY",
            "stat_jobs_in_queue": len(stat_jobs),
            "urgent_stat_jobs_in_queue": len(urgent_stat_jobs),
            "next_stat_release_time": np.nan,
            "time_to_next_stat": np.nan,
            "lookahead_window": lookahead_window,
            "lookahead_reservation_active": 0,
            "reservation_wait": 0,
            "candidate_pool_size_after_guard": len(urgent_stat_jobs),
        }

    if stat_jobs:
        return stat_jobs, {
            "stat_guard_active": 1,
            "stat_guard_reason": "STAT_ONLY",
            "stat_jobs_in_queue": len(stat_jobs),
            "urgent_stat_jobs_in_queue": 0,
            "next_stat_release_time": np.nan,
            "time_to_next_stat": np.nan,
            "lookahead_window": lookahead_window,
            "lookahead_reservation_active": 0,
            "reservation_wait": 0,
            "candidate_pool_size_after_guard": len(stat_jobs),
        }

    nsr = next_stat_release_time(unscheduled, t)
    time_to_next_stat = nsr - t if np.isfinite(nsr) else np.inf

    if np.isfinite(nsr) and time_to_next_stat <= lookahead_window:
        short_jobs = [
            j for j in queue
            if not is_stat(j)
            and float(j["processing_time"]) <= max(0.0, time_to_next_stat)
        ]

        if short_jobs:
            return short_jobs, {
                "stat_guard_active": 1,
                "stat_guard_reason": "IMMINENT_STAT_SHORT_JOB_ONLY",
                "stat_jobs_in_queue": 0,
                "urgent_stat_jobs_in_queue": 0,
                "next_stat_release_time": float(nsr),
                "time_to_next_stat": float(time_to_next_stat),
                "lookahead_window": float(lookahead_window),
                "lookahead_reservation_active": 1,
                "reservation_wait": 0,
                "candidate_pool_size_after_guard": len(short_jobs),
            }

        return [], {
            "stat_guard_active": 1,
            "stat_guard_reason": "IMMINENT_STAT_RESERVATION_WAIT",
            "stat_jobs_in_queue": 0,
            "urgent_stat_jobs_in_queue": 0,
            "next_stat_release_time": float(nsr),
            "time_to_next_stat": float(time_to_next_stat),
            "lookahead_window": float(lookahead_window),
            "lookahead_reservation_active": 1,
            "reservation_wait": 1,
            "candidate_pool_size_after_guard": 0,
        }

    return queue, {
        "stat_guard_active": 0,
        "stat_guard_reason": "NO_STAT_GUARD",
        "stat_jobs_in_queue": 0,
        "urgent_stat_jobs_in_queue": 0,
        "next_stat_release_time": float(nsr) if np.isfinite(nsr) else np.nan,
        "time_to_next_stat": float(time_to_next_stat) if np.isfinite(time_to_next_stat) else np.nan,
        "lookahead_window": float(lookahead_window),
        "lookahead_reservation_active": 0,
        "reservation_wait": 0,
        "candidate_pool_size_after_guard": len(queue),
    }


# ============================================================
# 6. FEATURE COMPUTATION
# ============================================================

def compute_candidate_features(
    candidate: Dict[str, Any],
    queue: List[Dict[str, Any]],
    candidate_pool: List[Dict[str, Any]],
    scheduled_rows: List[Dict[str, Any]],
    machines: List[str],
    selected_machine: str,
    t: float,
    pbar: float,
    w_high: float,
    guard_info: Dict[str, Any],
) -> Dict[str, Any]:

    n_machines = len(machines)

    slack_j = compute_slack(candidate, t)

    high_priority = is_high_priority(candidate, w_high)
    stat_flag = is_stat(candidate)
    is_critical = bool(stat_flag or slack_j <= pbar)

    if len(queue) > 0:
        max_queue_weight = max(float(j["priority_weight"]) for j in queue)
    else:
        max_queue_weight = float(candidate["priority_weight"])

    selected_has_max_queue_priority = int(
        float(candidate["priority_weight"]) >= max_queue_weight
    )

    # S1
    S1_priority_class_reason = int(
        high_priority and selected_has_max_queue_priority
    )

    S1_slack_urgency_reason = int(
        high_priority and slack_j <= THETA_1 * pbar
    )

    S1 = int(
        S1_priority_class_reason == 1
        or S1_slack_urgency_reason == 1
    )

    # S2
    alternatives = [
        j for j in queue
        if int(j["job_index"]) != int(candidate["job_index"])
    ]

    min_alt_p = (
        min(float(j["processing_time"]) for j in alternatives)
        if alternatives else float(pbar)
    )

    S2_near_due_reason = int(
        slack_j > 0
        and slack_j <= THETA_2 * pbar
    )

    S2_delay_crossing_reason = int(
        slack_j > 0
        and (slack_j - min_alt_p) <= 0
    )

    S2_tardiness_containment_reason = int(
        slack_j <= 0
    )

    S2 = int(
        S2_near_due_reason == 1
        or S2_delay_crossing_reason == 1
        or S2_tardiness_containment_reason == 1
    )

    # S3
    loads = machine_loads_at_time(
        scheduled_rows=scheduled_rows,
        machines=machines,
        t=t,
    )

    if loads:
        load_values = list(loads.values())
        mean_load = float(np.mean(load_values))
        max_load = float(np.max(load_values))
        min_load = float(np.min(load_values))
        load_imbalance = max_load / (mean_load + EPS)
    else:
        mean_load = 0.0
        max_load = 0.0
        min_load = 0.0
        load_imbalance = 0.0

    compatible = compatible_machine_list(candidate, machines)

    least_loaded_selected = selected_machine_is_least_loaded(
        loads=loads,
        selected_machine=selected_machine,
        compatible_machines=compatible,
    )

    S3 = int(
        load_imbalance >= THETA_3
        and least_loaded_selected
    )

    # S4
    lower_priority_candidates = [
        j for j in queue
        if int(j["job_index"]) != int(candidate["job_index"])
        and float(j["priority_weight"]) < float(candidate["priority_weight"])
    ]

    if lower_priority_candidates:
        p_i_min = min(float(j["processing_time"]) for j in lower_priority_candidates)
        p_i_max = max(float(j["processing_time"]) for j in lower_priority_candidates)
    else:
        p_i_min = np.nan
        p_i_max = np.nan

    S4 = int(
        len(lower_priority_candidates) > 0
        and slack_j > 0
        and (slack_j - p_i_min) <= THETA_4 * pbar
    )

    # S5
    queue_size = len(queue)

    S5 = int(
        queue_size >= THETA_5 * max(1, n_machines)
    )

    any_pattern = int(any([S1, S2, S3, S4, S5]))

    critical_explained = int(
        is_critical and any([S1, S2, S4, S5])
    )

    stat_explained = int(
        stat_flag and any([S1, S4])
    )

    active_patterns = []

    if S1:
        active_patterns.append("S1")
    if S2:
        active_patterns.append("S2")
    if S3:
        active_patterns.append("S3")
    if S4:
        active_patterns.append("S4")
    if S5:
        active_patterns.append("S5")

    dominant_pattern = active_patterns[0] if active_patterns else ""

    return {
        "slack_at_dispatch": slack_j,
        "pbar_instance": float(pbar),
        "w_high_threshold": float(w_high),

        "high_priority": int(high_priority),
        "is_STAT": int(stat_flag),
        "is_critical": int(is_critical),

        "queue_size": int(queue_size),
        "candidate_pool_size": int(len(candidate_pool)),
        "max_queue_weight": float(max_queue_weight),
        "selected_has_max_queue_priority": int(selected_has_max_queue_priority),

        "stat_guard_active": int(guard_info["stat_guard_active"]),
        "stat_guard_reason": guard_info["stat_guard_reason"],
        "stat_jobs_in_queue": int(guard_info["stat_jobs_in_queue"]),
        "urgent_stat_jobs_in_queue": int(guard_info["urgent_stat_jobs_in_queue"]),
        "candidate_pool_size_after_guard": int(guard_info["candidate_pool_size_after_guard"]),

        "next_stat_release_time": guard_info["next_stat_release_time"],
        "time_to_next_stat": guard_info["time_to_next_stat"],
        "lookahead_window": guard_info["lookahead_window"],
        "lookahead_reservation_active": int(guard_info["lookahead_reservation_active"]),
        "reservation_wait": int(guard_info["reservation_wait"]),

        "mean_machine_load": float(mean_load),
        "max_machine_load": float(max_load),
        "min_machine_load": float(min_load),
        "load_imbalance": float(load_imbalance),
        "selected_machine_least_loaded": int(least_loaded_selected),

        "min_alt_processing_time": float(min_alt_p),
        "lower_priority_candidate_count": int(len(lower_priority_candidates)),
        "lower_priority_min_processing_time": p_i_min,
        "lower_priority_max_processing_time": p_i_max,

        "S1_priority_slack_protection": S1,
        "S1_priority_class_reason": S1_priority_class_reason,
        "S1_slack_urgency_reason": S1_slack_urgency_reason,

        "S2_lookahead_tardiness_avoidance": S2,
        "S2_near_due_reason": S2_near_due_reason,
        "S2_delay_crossing_reason": S2_delay_crossing_reason,
        "S2_tardiness_containment_reason": S2_tardiness_containment_reason,

        "S3_congestion_aware_assignment": S3,
        "S4_slack_sacrifice_prevention": S4,
        "S5_burst_window_family_repair": S5,

        "any_pattern_active": any_pattern,
        "active_patterns": "|".join(active_patterns),
        "active_patterns_json": json_dumps_safe(active_patterns),
        "dominant_pattern": dominant_pattern,

        "critical_explained": critical_explained,
        "stat_explained": stat_explained,
    }


# ============================================================
# 7. SCORE
# ============================================================

def compute_esi_hh_score(
    candidate: Dict[str, Any],
    features: Dict[str, Any],
    t: float,
    pbar: float,
) -> Dict[str, float]:

    slack_j = float(features["slack_at_dispatch"])
    p_j = float(candidate["processing_time"])
    d_j = float(candidate["due_date"])
    r_j = float(candidate["release_time"])
    w_j = float(candidate["priority_weight"])

    priority_class = str(candidate["priority_class"])

    projected_completion = t + p_j
    projected_tardiness = max(0.0, projected_completion - d_j)

    tardiness_risk_raw = max(0.0, -slack_j) + projected_tardiness
    tardiness_risk_capped = min(tardiness_risk_raw, 4.0 * max(pbar, EPS))

    tardiness_factor = class_tardiness_factor(candidate)

    slack_urgency = max(
        0.0,
        (THETA_2 * pbar - slack_j) / max(pbar, EPS),
    )

    fifo_pressure = max(0.0, t - r_j)

    edd_pressure = max(
        0.0,
        1.0 / max(1.0, d_j - t),
    )

    s2_due_active = int(
        features["S2_near_due_reason"] == 1
        or features["S2_delay_crossing_reason"] == 1
    )

    s2_containment_active = int(
        features["S2_tardiness_containment_reason"] == 1
    )

    s2_due_score = SCORE_WEIGHTS["S2_due_risk"] * s2_due_active
    s2_containment_score = SCORE_WEIGHTS["S2_containment"] * s2_containment_active

    stat_bonus = 0.0

    if priority_class == "STAT":
        stat_bonus += SCORE_WEIGHTS["stat_bonus"]

        if slack_j <= STAT_URGENT_THETA * pbar:
            stat_bonus += SCORE_WEIGHTS["urgent_stat_bonus"]

    pattern_score = (
        SCORE_WEIGHTS["S1"] * features["S1_priority_slack_protection"]
        + s2_due_score
        + s2_containment_score
        + SCORE_WEIGHTS["S3"] * features["S3_congestion_aware_assignment"]
        + SCORE_WEIGHTS["S4"] * features["S4_slack_sacrifice_prevention"]
        + SCORE_WEIGHTS["S5"] * features["S5_burst_window_family_repair"]
    )

    priority_score = SCORE_WEIGHTS["priority"] * w_j

    tardiness_score = (
        SCORE_WEIGHTS["tardiness_risk"]
        * w_j
        * tardiness_risk_capped
        * tardiness_factor
    )

    slack_score = SCORE_WEIGHTS["slack_urgency"] * w_j * slack_urgency

    fifo_score = SCORE_WEIGHTS["fifo"] * fifo_pressure
    edd_score = SCORE_WEIGHTS["edd"] * edd_pressure

    total_score = (
        pattern_score
        + priority_score
        + stat_bonus
        + tardiness_score
        + slack_score
        + fifo_score
        + edd_score
    )

    return {
        "esi_hh_score": float(total_score),
        "pattern_score": float(pattern_score),
        "priority_score": float(priority_score),
        "stat_bonus_score": float(stat_bonus),
        "tardiness_score": float(tardiness_score),
        "slack_score": float(slack_score),
        "fifo_score": float(fifo_score),
        "edd_score": float(edd_score),
        "s2_due_score": float(s2_due_score),
        "s2_containment_score": float(s2_containment_score),
        "projected_completion": float(projected_completion),
        "projected_tardiness": float(projected_tardiness),
        "tardiness_risk_raw": float(tardiness_risk_raw),
        "tardiness_risk_capped": float(tardiness_risk_capped),
        "tardiness_factor": float(tardiness_factor),
        "slack_urgency": float(slack_urgency),
    }


# ============================================================
# 8. LOCAL REPAIR
# ============================================================

def local_cost_for_candidate(
    candidate: Dict[str, Any],
    features: Dict[str, Any],
    t: float,
    pbar: float,
) -> float:
    """
    Local repair objective.

    Lower is better.

    This is deliberately not the same as the ESI-HH score.
    It estimates immediate local damage:
    - weighted tardiness,
    - STAT lateness penalty,
    - critical explanation loss.
    """

    p = float(candidate["processing_time"])
    d = float(candidate["due_date"])
    w = float(candidate["priority_weight"])

    completion = t + p
    tardiness = max(0.0, completion - d)

    stat_penalty = 0.0
    if is_stat(candidate):
        stat_penalty = 5000.0 * tardiness

    critical_penalty = 0.0
    if features["is_critical"] == 1 and features["critical_explained"] == 0:
        critical_penalty = 2000.0

    stat_explain_penalty = 0.0
    if features["is_STAT"] == 1 and features["stat_explained"] == 0:
        stat_explain_penalty = 3000.0

    # S2 containment is allowed but not encouraged to dominate local repair.
    containment_penalty = 0.0
    if (
        features["S2_tardiness_containment_reason"] == 1
        and not is_stat(candidate)
    ):
        containment_penalty = 0.15 * w * tardiness

    return (
        w * tardiness
        + stat_penalty
        + critical_penalty
        + stat_explain_penalty
        + containment_penalty
    )


def maybe_apply_s5_local_repair(
    selected_job: Dict[str, Any],
    selected_features: Dict[str, Any],
    selected_score_parts: Dict[str, float],
    feasible_candidates: List[Dict[str, Any]],
    queue: List[Dict[str, Any]],
    scheduled_rows: List[Dict[str, Any]],
    machines: List[str],
    selected_machine: str,
    t: float,
    pbar: float,
    w_high: float,
    guard_info: Dict[str, Any],
    instance_meta: Dict[str, Any],
    decision_index: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float], Optional[Dict[str, Any]]]:
    """
    Real S5-triggered local repair.

    If S5 is active for the initial selected job, evaluate a small candidate
    neighborhood and allow replacement if:
    - the replacement improves local cost,
    - STAT safety is preserved,
    - critical explanation is preserved.
    """

    if not ENABLE_S5_LOCAL_REPAIR:
        return selected_job, selected_features, selected_score_parts, None

    if selected_features.get("S5_burst_window_family_repair", 0) != 1:
        return selected_job, selected_features, selected_score_parts, None

    # Guard-restricted pool is respected. We do not repair outside the candidate pool.
    candidates = feasible_candidates[:]

    scored_for_repair = []

    for cand in candidates:
        features = compute_candidate_features(
            candidate=cand,
            queue=queue,
            candidate_pool=feasible_candidates,
            scheduled_rows=scheduled_rows,
            machines=machines,
            selected_machine=selected_machine,
            t=t,
            pbar=pbar,
            w_high=w_high,
            guard_info=guard_info,
        )

        score_parts = compute_esi_hh_score(
            candidate=cand,
            features=features,
            t=t,
            pbar=pbar,
        )

        local_cost = local_cost_for_candidate(
            candidate=cand,
            features=features,
            t=t,
            pbar=pbar,
        )

        scored_for_repair.append(
            {
                "candidate": cand,
                "features": features,
                "score_parts": score_parts,
                "local_cost": local_cost,
            }
        )

    scored_for_repair = sorted(
        scored_for_repair,
        key=lambda x: (
            x["local_cost"],
            -float(x["candidate"]["priority_weight"]),
            float(x["candidate"]["due_date"]),
            float(x["candidate"]["processing_time"]),
            int(x["candidate"]["job_index"]),
        )
    )

    repair_pool = scored_for_repair[:REPAIR_TOP_L]

    original_cost = local_cost_for_candidate(
        candidate=selected_job,
        features=selected_features,
        t=t,
        pbar=pbar,
    )

    best = repair_pool[0]

    if int(best["candidate"]["job_index"]) == int(selected_job["job_index"]):
        return selected_job, selected_features, selected_score_parts, None

    delta = original_cost - best["local_cost"]

    if delta <= REPAIR_MIN_DELTA:
        return selected_job, selected_features, selected_score_parts, None

    # Preserve STAT safety:
    # If selected job is STAT, replacement must also be STAT.
    if is_stat(selected_job) and not is_stat(best["candidate"]):
        return selected_job, selected_features, selected_score_parts, None

    # If guard says STAT_ONLY / URGENT_STAT_ONLY, replacement is already inside pool,
    # but keep explicit trace.
    stat_safety_preserved = 1

    # Preserve explanation for critical decisions:
    explanation_preserved = int(
        best["features"]["critical_explained"] >= selected_features["critical_explained"]
    )

    if explanation_preserved != 1:
        return selected_job, selected_features, selected_score_parts, None

    repair_record = {
        "instance_id": instance_meta["instance_id"],
        "split": instance_meta["split"],
        "scenario": instance_meta["scenario"],
        "capacity_regime": instance_meta["capacity_regime"],
        "n_machines": instance_meta["n_machines"],
        "decision_index": decision_index,
        "time": float(t),
        "machine": selected_machine,

        "trigger": "S5",
        "repair_action": "LOCAL_CANDIDATE_REPLACEMENT",
        "repair_reason": "S5_BURST_WINDOW_LOCAL_REPAIR",

        "original_job_index": int(selected_job["job_index"]),
        "original_job_id": selected_job["job_id"],
        "original_priority_class": selected_job["priority_class"],
        "original_active_patterns": active_pattern_list(selected_features),
        "original_local_cost": float(original_cost),

        "repaired_job_index": int(best["candidate"]["job_index"]),
        "repaired_job_id": best["candidate"]["job_id"],
        "repaired_priority_class": best["candidate"]["priority_class"],
        "repaired_active_patterns": active_pattern_list(best["features"]),
        "repaired_local_cost": float(best["local_cost"]),

        "delta_projected_local_cost": float(delta),
        "stat_safety_preserved": int(stat_safety_preserved),
        "explanation_preserved": int(explanation_preserved),
        "guard_reason": guard_info["stat_guard_reason"],
        "repair_pool_size": len(repair_pool),
        "queue_size": int(len(queue)),
    }

    return best["candidate"], best["features"], best["score_parts"], repair_record


# ============================================================
# 9. SELECTION
# ============================================================

def select_job_for_machine(
    queue: List[Dict[str, Any]],
    unscheduled: Dict[int, Dict[str, Any]],
    scheduled_rows: List[Dict[str, Any]],
    machines: List[str],
    selected_machine: str,
    t: float,
    pbar: float,
    w_high: float,
    instance_meta: Dict[str, Any],
    decision_index: int,
) -> Tuple[
    Optional[Dict[str, Any]],
    Optional[Dict[str, Any]],
    Optional[Dict[str, float]],
    Dict[str, Any],
    Optional[Dict[str, Any]],
    List[Dict[str, Any]],
]:

    candidate_pool, guard_info = apply_stat_safety_guard(
        queue=queue,
        unscheduled=unscheduled,
        t=t,
        pbar=pbar,
    )

    if not candidate_pool:
        return None, None, None, guard_info, None, []

    feasible_candidates = [
        j for j in candidate_pool
        if selected_machine in compatible_machine_list(j, machines)
    ]

    if not feasible_candidates:
        feasible_candidates = candidate_pool

    if not feasible_candidates:
        feasible_candidates = queue

    scored = []

    for candidate in feasible_candidates:
        features = compute_candidate_features(
            candidate=candidate,
            queue=queue,
            candidate_pool=feasible_candidates,
            scheduled_rows=scheduled_rows,
            machines=machines,
            selected_machine=selected_machine,
            t=t,
            pbar=pbar,
            w_high=w_high,
            guard_info=guard_info,
        )

        score_parts = compute_esi_hh_score(
            candidate=candidate,
            features=features,
            t=t,
            pbar=pbar,
        )

        stat_flag = 1 if is_stat(candidate) else 0

        sort_key = (
            score_parts["esi_hh_score"],
            stat_flag,
            float(candidate["priority_weight"]),
            -float(candidate["due_date"]),
            -float(candidate["release_time"]),
            -float(candidate["processing_time"]),
            -int(candidate["job_index"]),
        )

        scored.append((sort_key, candidate, features, score_parts))

    scored = sorted(scored, key=lambda x: x[0], reverse=True)

    _, selected_job, selected_features, selected_score_parts = scored[0]

    selected_job, selected_features, selected_score_parts, repair_record = (
        maybe_apply_s5_local_repair(
            selected_job=selected_job,
            selected_features=selected_features,
            selected_score_parts=selected_score_parts,
            feasible_candidates=feasible_candidates,
            queue=queue,
            scheduled_rows=scheduled_rows,
            machines=machines,
            selected_machine=selected_machine,
            t=t,
            pbar=pbar,
            w_high=w_high,
            guard_info=guard_info,
            instance_meta=instance_meta,
            decision_index=decision_index,
        )
    )

    return (
        selected_job,
        selected_features,
        selected_score_parts,
        guard_info,
        repair_record,
        feasible_candidates,
    )


# ============================================================
# 10. SUMMARY HELPERS
# ============================================================

def class_metrics(df: pd.DataFrame, cls: str) -> Dict[str, Any]:
    g = df[df["priority_class"] == cls]

    prefix = cls

    if len(g) == 0:
        return {
            f"{prefix}_n": 0,
            f"{prefix}_late_rate": np.nan,
            f"{prefix}_mean_tardiness": np.nan,
            f"{prefix}_total_tardiness": np.nan,
            f"{prefix}_total_weighted_tardiness": np.nan,
            f"{prefix}_max_tardiness": np.nan,
            f"{prefix}_mean_flow_time": np.nan,
        }

    return {
        f"{prefix}_n": int(len(g)),
        f"{prefix}_late_rate": float((g["tardiness"] > 0).mean()),
        f"{prefix}_mean_tardiness": float(g["tardiness"].mean()),
        f"{prefix}_total_tardiness": float(g["tardiness"].sum()),
        f"{prefix}_total_weighted_tardiness": float(g["weighted_tardiness"].sum()),
        f"{prefix}_max_tardiness": float(g["tardiness"].max()),
        f"{prefix}_mean_flow_time": float(g["flow_time"].mean()),
    }


def machine_metrics(df: pd.DataFrame, machines: List[str]) -> Dict[str, Any]:
    if len(df) == 0:
        return {
            "machine_load_json": "{}",
            "machine_jobs_json": "{}",
            "machine_load_gap": np.nan,
            "machine_load_cv": np.nan,
        }

    machine_load = (
        df.groupby("assigned_machine")["processing_time"]
        .sum()
        .to_dict()
    )

    machine_jobs = (
        df.groupby("assigned_machine")["job_id"]
        .count()
        .to_dict()
    )

    for m in machines:
        machine_load.setdefault(m, 0.0)
        machine_jobs.setdefault(m, 0)

    loads = list(machine_load.values())

    load_gap = max(loads) - min(loads) if loads else np.nan

    load_cv = (
        float(np.std(loads) / np.mean(loads))
        if loads and np.mean(loads) > 0
        else np.nan
    )

    return {
        "machine_load_json": json_dumps_safe(machine_load),
        "machine_jobs_json": json_dumps_safe(machine_jobs),
        "machine_load_gap": float(load_gap),
        "machine_load_cv": float(load_cv),
    }


# ============================================================
# 11. DISPATCH SIMULATION
# ============================================================

def dispatch_instance(instance: Dict[str, Any]) -> Tuple[
    List[Dict[str, Any]],
    Dict[str, Any],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:

    instance_clock = time.perf_counter()

    instance_id = instance["instance_id"]
    split = instance["split"]
    scenario = instance.get("scenario")
    regime = instance.get("regime", scenario)
    capacity_regime = instance.get("capacity_regime")
    machines = list(instance["machines"])
    n_machines = len(machines)

    instance_meta = {
        "instance_id": instance_id,
        "split": split,
        "scenario": scenario,
        "regime": regime,
        "capacity_regime": capacity_regime,
        "n_machines": n_machines,
    }

    job_rows = [job_to_row(j) for j in instance["jobs"]]

    pbar = float(np.mean([j["processing_time"] for j in job_rows]))

    w_high = float(
        pd.Series([j["priority_weight"] for j in job_rows])
        .quantile(HIGH_PRIORITY_WEIGHT_QUANTILE)
    )

    unscheduled = {
        int(j["job_index"]): j
        for j in job_rows
    }

    machine_available = {m: 0.0 for m in machines}

    scheduled_rows = []
    dispatch_logs = []
    repair_logs = []

    decision_counter = 0
    reservation_wait_count = 0
    total_reservation_wait_time = 0.0

    while unscheduled:
        t = min(machine_available.values())

        free_machines = [
            m for m in machines
            if machine_available[m] <= t + EPS
        ]

        queue = released_queue(unscheduled, t)

        if not queue:
            nr = next_release_time(unscheduled)

            if not np.isfinite(nr):
                break

            for m in free_machines:
                machine_available[m] = max(machine_available[m], nr)

            continue

        for m in sorted(free_machines):
            queue = released_queue(unscheduled, t)

            if not queue:
                break

            decision_clock = time.perf_counter()

            (
                selected_job,
                features,
                score_parts,
                guard_info,
                repair_record,
                feasible_candidates,
            ) = select_job_for_machine(
                queue=queue,
                unscheduled=unscheduled,
                scheduled_rows=scheduled_rows,
                machines=machines,
                selected_machine=m,
                t=t,
                pbar=pbar,
                w_high=w_high,
                instance_meta=instance_meta,
                decision_index=decision_counter,
            )

            decision_time_ms = 1000.0 * (time.perf_counter() - decision_clock)

            if selected_job is None:
                wait_until = guard_info.get("next_stat_release_time", np.nan)

                if np.isfinite(wait_until) and wait_until > t:
                    wait_time = float(wait_until - t)
                    machine_available[m] = wait_until
                    reservation_wait_count += 1
                    total_reservation_wait_time += wait_time

                    dispatch_logs.append({
                        **instance_meta,
                        "decision_index": decision_counter,
                        "time": float(t),
                        "machine": m,
                        "event_type": "RESERVATION_WAIT",
                        "selected_job_id": None,
                        "selected_job_index": None,
                        "active_patterns": [],
                        "active_patterns_json": "[]",
                        "score_terms": {},
                        "score_terms_json": "{}",
                        "explanation_terms": {
                            "guard_reason": guard_info["stat_guard_reason"],
                            "wait_until": wait_until,
                            "wait_time": wait_time,
                        },
                        "explanation_terms_json": json_dumps_safe({
                            "guard_reason": guard_info["stat_guard_reason"],
                            "wait_until": wait_until,
                            "wait_time": wait_time,
                        }),
                        "is_critical": 0,
                        "is_STAT": 0,
                        "critical_explained": 0,
                        "stat_explained": 0,
                        "repair_applied": 0,
                        "decision_time_ms": decision_time_ms,
                    })

                    decision_counter += 1
                    continue

                nr = next_release_time(unscheduled)

                if np.isfinite(nr) and nr > t:
                    machine_available[m] = nr
                    continue

                break

            if repair_record is not None:
                repair_record["decision_time_ms"] = decision_time_ms
                repair_logs.append(repair_record)

            j_idx = int(selected_job["job_index"])
            p_j = float(selected_job["processing_time"])
            d_j = float(selected_job["due_date"])
            r_j = float(selected_job["release_time"])
            w_j = float(selected_job["priority_weight"])

            start_time = max(t, r_j)
            completion_time = start_time + p_j
            tardiness = max(0.0, completion_time - d_j)
            lateness = completion_time - d_j
            flow_time = completion_time - r_j

            active_patterns = active_pattern_list(features)

            score_terms = {
                "esi_hh_score": score_parts["esi_hh_score"],
                "pattern_score": score_parts["pattern_score"],
                "priority_score": score_parts["priority_score"],
                "stat_bonus_score": score_parts["stat_bonus_score"],
                "tardiness_score": score_parts["tardiness_score"],
                "slack_score": score_parts["slack_score"],
                "fifo_score": score_parts["fifo_score"],
                "edd_score": score_parts["edd_score"],
                "s2_due_score": score_parts["s2_due_score"],
                "s2_containment_score": score_parts["s2_containment_score"],
            }

            explanation_terms = {
                "active_patterns": active_patterns,
                "dominant_pattern": features["dominant_pattern"],
                "guard_reason": features["stat_guard_reason"],
                "S1_priority_class_reason": features["S1_priority_class_reason"],
                "S1_slack_urgency_reason": features["S1_slack_urgency_reason"],
                "S2_near_due_reason": features["S2_near_due_reason"],
                "S2_delay_crossing_reason": features["S2_delay_crossing_reason"],
                "S2_tardiness_containment_reason": features["S2_tardiness_containment_reason"],
                "S3_least_loaded": features["selected_machine_least_loaded"],
                "S4_lower_priority_candidates": features["lower_priority_candidate_count"],
                "S5_queue_burst": features["S5_burst_window_family_repair"],
                "repair_applied": int(repair_record is not None),
            }

            row = {
                **instance_meta,
                "decision_index": decision_counter,
                "job_index": j_idx,
                "job_id": selected_job["job_id"],
                "ornekno": selected_job.get("ornekno", ""),
                "tup_adi": selected_job.get("tup_adi", ""),
                "priority_class": selected_job["priority_class"],
                "priority_weight": w_j,

                "release_time": r_j,
                "processing_time": p_j,
                "due_date": d_j,
                "due_allowance": selected_job.get("due_allowance", np.nan),

                "assigned_machine": m,
                "start_time": start_time,
                "completion_time": completion_time,

                "tardiness": tardiness,
                "weighted_tardiness": w_j * tardiness,
                "lateness": lateness,
                "flow_time": flow_time,
                "is_late": int(tardiness > 0),

                "compatible_machines": " | ".join(
                    compatible_machine_list(selected_job, machines)
                ),
                "observed_device": selected_job.get("observed_device", ""),
                "row_count": selected_job.get("row_count", np.nan),
                "n_tests": selected_job.get("n_tests", np.nan),

                "policy": "ESI_HH_v4L_LOGGER_ONLY",
                "dispatcher_type": "interpretable_expert_hybrid_heuristic_logger_only",

                "decision_time_ms": decision_time_ms,
                "repair_applied": int(repair_record is not None),
                "repair_reason": (
                    repair_record["repair_reason"]
                    if repair_record is not None
                    else ""
                ),
                "active_patterns_json": json_dumps_safe(active_patterns),
                "score_terms_json": json_dumps_safe(score_terms),
                "explanation_terms_json": json_dumps_safe(explanation_terms),
            }

            row.update(features)
            row.update(score_parts)

            scheduled_rows.append(row)

            dispatch_logs.append({
                **instance_meta,
                "decision_index": decision_counter,
                "time": float(t),
                "machine": m,
                "event_type": "DISPATCH",
                "selected_job_id": selected_job["job_id"],
                "selected_job_index": j_idx,
                "priority_class": selected_job["priority_class"],
                "active_patterns": active_patterns,
                "active_patterns_json": json_dumps_safe(active_patterns),
                "score_terms": score_terms,
                "score_terms_json": json_dumps_safe(score_terms),
                "explanation_terms": explanation_terms,
                "explanation_terms_json": json_dumps_safe(explanation_terms),
                "is_critical": int(features["is_critical"]),
                "is_STAT": int(features["is_STAT"]),
                "critical_explained": int(features["critical_explained"]),
                "stat_explained": int(features["stat_explained"]),
                "repair_applied": int(repair_record is not None),
                "decision_time_ms": decision_time_ms,
            })

            machine_available[m] = completion_time
            del unscheduled[j_idx]

            decision_counter += 1

    solve_time = time.perf_counter() - instance_clock

    summary = summarize_dispatch_solution(
        instance=instance,
        scheduled_rows=scheduled_rows,
        solve_time_sec=solve_time,
        reservation_wait_count=reservation_wait_count,
        total_reservation_wait_time=total_reservation_wait_time,
        dispatch_logs=dispatch_logs,
        repair_logs=repair_logs,
    )

    return scheduled_rows, summary, dispatch_logs, repair_logs


# ============================================================
# 12. SUMMARY
# ============================================================

def summarize_dispatch_solution(
    instance: Dict[str, Any],
    scheduled_rows: List[Dict[str, Any]],
    solve_time_sec: float,
    reservation_wait_count: int,
    total_reservation_wait_time: float,
    dispatch_logs: List[Dict[str, Any]],
    repair_logs: List[Dict[str, Any]],
) -> Dict[str, Any]:

    df = pd.DataFrame(scheduled_rows)
    log_df = pd.DataFrame(dispatch_logs)

    machines = list(instance["machines"])

    if len(df) == 0:
        return {
            "instance_id": instance["instance_id"],
            "split": instance["split"],
            "scenario": instance.get("scenario"),
            "capacity_regime": instance.get("capacity_regime"),
            "n_jobs": 0,
            "n_machines": len(machines),
            "policy": "ESI_HH_v4L_LOGGER_ONLY",
            "solve_time_sec": solve_time_sec,
            "avg_decision_time_ms": np.nan,
        }

    n_jobs = len(df)

    total_weighted_tardiness = float(df["weighted_tardiness"].sum())
    total_tardiness = float(df["tardiness"].sum())
    mean_tardiness = float(df["tardiness"].mean())
    max_tardiness = float(df["tardiness"].max())
    late_rate = float((df["tardiness"] > 0).mean())
    mean_flow_time = float(df["flow_time"].mean())

    EC = safe_div(df["any_pattern_active"].sum(), n_jobs)

    critical = df[df["is_critical"] == 1]
    stat = df[df["is_STAT"] == 1]

    CDC = safe_div(
        critical["critical_explained"].sum(),
        len(critical),
    )

    CDC_STAT = safe_div(
        stat["stat_explained"].sum(),
        len(stat),
    )

    stat_guard_rate = float(df["stat_guard_active"].mean())
    urgent_stat_guard_rate = float(
        (df["stat_guard_reason"] == "URGENT_STAT_ONLY").mean()
    )
    lookahead_reservation_rate = float(df["lookahead_reservation_active"].mean())

    # True decision-level ADT from dispatch log.
    ADT_ms = float(log_df["decision_time_ms"].mean()) if len(log_df) else np.nan

    # Repair traceability.
    s5_decisions = int(df["S5_burst_window_family_repair"].sum())
    repair_count = int(len(repair_logs))

    RT = safe_div(repair_count, s5_decisions)

    repair_improvement_sum = (
        float(sum(r["delta_projected_local_cost"] for r in repair_logs))
        if repair_logs else 0.0
    )

    summary = {
        "instance_id": instance["instance_id"],
        "split": instance["split"],
        "scenario": instance.get("scenario"),
        "regime": instance.get("regime", instance.get("scenario")),
        "capacity_regime": instance.get("capacity_regime"),
        "n_jobs": n_jobs,
        "n_machines": len(machines),

        "policy": "ESI_HH_v4L_LOGGER_ONLY",
        "dispatcher_type": "interpretable_expert_hybrid_heuristic_logger_only",

        "total_weighted_tardiness": total_weighted_tardiness,
        "total_tardiness": total_tardiness,
        "mean_tardiness": mean_tardiness,
        "max_tardiness": max_tardiness,
        "late_rate": late_rate,
        "mean_flow_time": mean_flow_time,

        "EC_explanation_coverage": EC,
        "n_critical_decisions": int(len(critical)),
        "CDC_critical_decision_coverage": CDC,
        "n_STAT_decisions": int(len(stat)),
        "CDC_STAT": CDC_STAT,

        "S1_rate": float(df["S1_priority_slack_protection"].mean()),
        "S2_rate": float(df["S2_lookahead_tardiness_avoidance"].mean()),
        "S3_rate": float(df["S3_congestion_aware_assignment"].mean()),
        "S4_rate": float(df["S4_slack_sacrifice_prevention"].mean()),
        "S5_rate": float(df["S5_burst_window_family_repair"].mean()),

        "stat_guard_rate": stat_guard_rate,
        "urgent_stat_guard_rate": urgent_stat_guard_rate,
        "lookahead_reservation_rate": lookahead_reservation_rate,
        "reservation_wait_count": int(reservation_wait_count),
        "total_reservation_wait_time": float(total_reservation_wait_time),
        "mean_reservation_wait_time_per_job": safe_div(total_reservation_wait_time, n_jobs),

        "repair_count": repair_count,
        "S5_decision_count": s5_decisions,
        "RT_repair_traceability": RT,
        "repair_improvement_sum": repair_improvement_sum,

        "mean_esi_hh_score": float(df["esi_hh_score"].mean()),
        "mean_pattern_score": float(df["pattern_score"].mean()),
        "mean_priority_score": float(df["priority_score"].mean()),
        "mean_stat_bonus_score": float(df["stat_bonus_score"].mean()),
        "mean_tardiness_score": float(df["tardiness_score"].mean()),
        "mean_slack_score": float(df["slack_score"].mean()),
        "mean_s2_due_score": float(df["s2_due_score"].mean()),
        "mean_s2_containment_score": float(df["s2_containment_score"].mean()),

        "solve_time_sec": float(solve_time_sec),
        "avg_decision_time_ms": ADT_ms,

        "scenario_release_compression": instance.get("scenario_release_compression"),
        "due_STAT": instance["scenario_due_allowances_min"]["STAT"],
        "due_inpatient": instance["scenario_due_allowances_min"]["inpatient"],
        "due_routine": instance["scenario_due_allowances_min"]["routine"],
    }

    summary.update(class_metrics(df, "STAT"))
    summary.update(class_metrics(df, "inpatient"))
    summary.update(class_metrics(df, "routine"))
    summary.update(machine_metrics(df, machines))

    return summary


# ============================================================
# 13. ALARM REPORT
# ============================================================

def write_alarm_report(summary_df: pd.DataFrame):
    lines = []

    lines.append("ESI-HH Dispatch Alarm Report - v4L Logger-Only Final Method")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Total instances: {len(summary_df)}")
    lines.append("")

    if len(summary_df) == 0:
        lines.append("No summary rows.")
        with open(OUT_ALARM, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return

    lines.append("Overall performance")
    lines.append("-" * 80)
    lines.append(f"Mean total weighted tardiness: {summary_df['total_weighted_tardiness'].mean():.4f}")
    lines.append(f"Mean late rate: {summary_df['late_rate'].mean():.4f}")
    lines.append(f"Mean STAT late rate: {summary_df['STAT_late_rate'].mean():.4f}")
    lines.append(f"Mean solve time sec: {summary_df['solve_time_sec'].mean():.6f}")
    lines.append(f"Mean decision time ms: {summary_df['avg_decision_time_ms'].mean():.6f}")
    lines.append("")

    lines.append("Explanation validation")
    lines.append("-" * 80)
    lines.append(f"Mean EC: {summary_df['EC_explanation_coverage'].mean():.4f}")
    lines.append(f"Mean CDC: {summary_df['CDC_critical_decision_coverage'].mean():.4f}")
    lines.append(f"Mean CDC_STAT: {summary_df['CDC_STAT'].mean():.4f}")
    lines.append("")

    lines.append("STAT safety and lookahead guard")
    lines.append("-" * 80)
    lines.append(f"Mean STAT guard rate: {summary_df['stat_guard_rate'].mean():.4f}")
    lines.append(f"Mean urgent STAT guard rate: {summary_df['urgent_stat_guard_rate'].mean():.4f}")
    lines.append(f"Mean lookahead reservation rate: {summary_df['lookahead_reservation_rate'].mean():.4f}")
    lines.append(f"Mean reservation wait count: {summary_df['reservation_wait_count'].mean():.4f}")
    lines.append(f"Mean reservation wait time: {summary_df['total_reservation_wait_time'].mean():.4f}")
    lines.append("")

    lines.append("Repair validation")
    lines.append("-" * 80)
    lines.append(f"Mean repair count: {summary_df['repair_count'].mean():.4f}")
    lines.append(f"Mean S5 decision count: {summary_df['S5_decision_count'].mean():.4f}")
    lines.append(f"Mean RT repair traceability: {summary_df['RT_repair_traceability'].mean():.4f}")
    lines.append(f"Mean repair improvement sum: {summary_df['repair_improvement_sum'].mean():.4f}")
    lines.append("")

    lines.append("Pattern rates")
    lines.append("-" * 80)
    for col in ["S1_rate", "S2_rate", "S3_rate", "S4_rate", "S5_rate"]:
        lines.append(f"{col}: {summary_df[col].mean():.4f}")

    lines.append("")
    lines.append("By scenario")
    lines.append("-" * 80)

    scenario_summary = (
        summary_df
        .groupby(["scenario", "capacity_regime", "n_machines"])
        .agg(
            n_instances=("instance_id", "count"),
            mean_wt=("total_weighted_tardiness", "mean"),
            mean_late_rate=("late_rate", "mean"),
            mean_STAT_late_rate=("STAT_late_rate", "mean"),
            mean_EC=("EC_explanation_coverage", "mean"),
            mean_CDC=("CDC_critical_decision_coverage", "mean"),
            mean_CDC_STAT=("CDC_STAT", "mean"),
            mean_RT=("RT_repair_traceability", "mean"),
            mean_repair_count=("repair_count", "mean"),
            mean_ADT_ms=("avg_decision_time_ms", "mean"),
        )
        .reset_index()
    )

    lines.append(scenario_summary.to_string(index=False))
    lines.append("")

    lines.append("Generated logs")
    lines.append("-" * 80)
    lines.append(str(OUT_DISPATCH_LOG))
    lines.append(str(OUT_REPAIR_LOG))
    lines.append("")

    lines.append("Interpretation notes")
    lines.append("-" * 80)
    lines.append(
        "ESI-HH v4 extends v3 with decision-level logging and a real "
        "S5-triggered local repair module."
    )
    lines.append(
        "RT is reported as zero in v4L because aggressive repair override is disabled; S5 remains available as a repair-trigger trace. The aggressive repair variant is reported separately as v4R."
    )
    lines.append(
        "ADT is computed from actual per-decision time.perf_counter() measurements."
    )
    lines.append(
        "The policy remains an interpretable expert system and does not use "
        "black-box reinforcement learning."
    )

    with open(OUT_ALARM, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# 14. MAIN
# ============================================================

def main():
    if OVERWRITE_OUTPUTS:
        for p in [OUT_JOBS, OUT_SUMMARY, OUT_DISPATCH_LOG, OUT_REPAIR_LOG, OUT_ALARM]:
            if p.exists():
                p.unlink()

    instance_files = collect_instance_files()

    print(f"\nTotal instances to dispatch: {len(instance_files)}")

    all_job_rows = []
    all_summary_rows = []
    all_dispatch_logs = []
    all_repair_logs = []

    for idx, path in enumerate(instance_files, start=1):
        print(f"\n[{idx}/{len(instance_files)}] Dispatching {path.name}")

        instance = read_json(path)

        scheduled_rows, summary, dispatch_logs, repair_logs = dispatch_instance(instance)

        all_job_rows.extend(scheduled_rows)
        all_summary_rows.append(summary)
        all_dispatch_logs.extend(dispatch_logs)
        all_repair_logs.extend(repair_logs)

        print(
            f"  WT={summary['total_weighted_tardiness']:.2f} "
            f"late={summary['late_rate']:.3f} "
            f"STAT_late={summary['STAT_late_rate']:.3f} "
            f"EC={summary['EC_explanation_coverage']:.3f} "
            f"CDC={summary['CDC_critical_decision_coverage']:.3f} "
            f"CDC_STAT={summary['CDC_STAT']:.3f} "
            f"repair_triggers={summary['S5_decision_count']} repairs={summary['repair_count']} "
            f"RT={summary['RT_repair_traceability']:.3f} "
            f"ADT={summary['avg_decision_time_ms']:.4f}ms"
        )

        if idx % 25 == 0:
            pd.DataFrame(all_job_rows).to_csv(
                OUT_JOBS,
                index=False,
                encoding="utf-8-sig",
            )

            pd.DataFrame(all_summary_rows).to_csv(
                OUT_SUMMARY,
                index=False,
                encoding="utf-8-sig",
            )

            write_jsonl(OUT_DISPATCH_LOG, all_dispatch_logs)
            write_jsonl(OUT_REPAIR_LOG, all_repair_logs)

            print("  incremental save done")

    jobs_df = pd.DataFrame(all_job_rows)
    summary_df = pd.DataFrame(all_summary_rows)

    jobs_df.to_csv(OUT_JOBS, index=False, encoding="utf-8-sig")
    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    write_jsonl(OUT_DISPATCH_LOG, all_dispatch_logs)
    write_jsonl(OUT_REPAIR_LOG, all_repair_logs)

    write_alarm_report(summary_df)

    print("\nSaved:")
    print(OUT_JOBS)
    print(OUT_SUMMARY)
    print(OUT_DISPATCH_LOG)
    print(OUT_REPAIR_LOG)
    print(OUT_ALARM)

    print("\nOverall summary:")
    print(
        summary_df[
            [
                "n_jobs",
                "total_weighted_tardiness",
                "late_rate",
                "STAT_late_rate",
                "EC_explanation_coverage",
                "CDC_critical_decision_coverage",
                "CDC_STAT",
                "repair_count",
                "RT_repair_traceability",
                "avg_decision_time_ms",
            ]
        ].describe()
    )

    print("\nBy scenario:")
    print(
        summary_df
        .groupby(["scenario", "capacity_regime", "n_machines"])
        .agg(
            n_instances=("instance_id", "count"),
            mean_wt=("total_weighted_tardiness", "mean"),
            mean_late_rate=("late_rate", "mean"),
            mean_STAT_late_rate=("STAT_late_rate", "mean"),
            mean_EC=("EC_explanation_coverage", "mean"),
            mean_CDC=("CDC_critical_decision_coverage", "mean"),
            mean_CDC_STAT=("CDC_STAT", "mean"),
            mean_RT=("RT_repair_traceability", "mean"),
            mean_repair_count=("repair_count", "mean"),
            mean_ADT_ms=("avg_decision_time_ms", "mean"),
        )
    )

    print("\nDone.")


if __name__ == "__main__":
    main()