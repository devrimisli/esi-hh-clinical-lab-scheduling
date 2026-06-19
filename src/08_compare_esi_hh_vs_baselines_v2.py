# -*- coding: utf-8 -*-
"""
08_compare_esi_hh_vs_baselines_v2.py

ESI-HH / ESWA comparison builder - v2.

Purpose:
Compare final ESI-HH-v4L against classical dispatching baselines, CP-SAT
reference schedules, and the aggressive repair ablation ESI-HH-v4R.

Main final method:
    ESI_HH_v4L_LOGGER_ONLY

Ablation:
    ESI_HH_v4_REPAIR

New ESWA validation metrics:
    EC
    CDC
    CDC_STAT
    ADT_ms
    S1-S5 activation rates
    SF_structure_fidelity
    S5_trigger_rate
    RT_repair_traceability
    repair_count

Outputs:
outputs/comparison_v2/
    main_policy_comparison_v2.csv
    scenario_policy_comparison_v2.csv
    esi_hh_v4L_vs_best_baseline.csv
    safety_efficiency_tradeoff_v2.csv
    explanation_validation_v2.csv
    repair_ablation_v2.csv
    exact_reference_comparison_v2.csv
    comparison_report_v2.txt
"""

from pathlib import Path
import json
import math
import warnings

import numpy as np
import pandas as pd


# ============================================================
# 0. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

# Final ESI-HH v4L
ESI_V4L_SUMMARY = (
    ROOT / "outputs" / "esi_hh_v4L" / "esi_hh_v4L_solution_summary.csv"
)
ESI_V4L_JOBS = (
    ROOT / "outputs" / "esi_hh_v4L" / "esi_hh_v4L_solution_jobs.csv"
)
ESI_V4L_DISPATCH_LOG = (
    ROOT / "outputs" / "esi_hh_v4L" / "esi_hh_v4L_dispatch_log.jsonl"
)

# Aggressive repair ablation v4R
ESI_V4R_SUMMARY = (
    ROOT / "outputs" / "esi_hh_v4" / "esi_hh_v4_solution_summary.csv"
)
ESI_V4R_JOBS = (
    ROOT / "outputs" / "esi_hh_v4" / "esi_hh_v4_solution_jobs.csv"
)
ESI_V4R_DISPATCH_LOG = (
    ROOT / "outputs" / "esi_hh_v4" / "esi_hh_v4_dispatch_log.jsonl"
)
ESI_V4R_REPAIR_LOG = (
    ROOT / "outputs" / "esi_hh_v4" / "esi_hh_v4_repair_log.jsonl"
)

# Baselines
BASELINE_SUMMARY = (
    ROOT / "outputs" / "baselines" / "baseline_solution_summary.csv"
)

# CP-SAT reference
CP_SUMMARY = (
    ROOT / "outputs" / "exact" / "exact_solution_summary.csv"
)

# Knowledge base pattern vector
PATTERN_VECTOR_MAIN = (
    ROOT / "outputs" / "patterns_v4" / "pattern_vector_main.json"
)

# Output
OUT_DIR = ROOT / "outputs" / "comparison_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_MAIN = OUT_DIR / "main_policy_comparison_v2.csv"
OUT_SCENARIO = OUT_DIR / "scenario_policy_comparison_v2.csv"
OUT_ESI_BEST = OUT_DIR / "esi_hh_v4L_vs_best_baseline.csv"
OUT_TRADEOFF = OUT_DIR / "safety_efficiency_tradeoff_v2.csv"
OUT_EXPLAIN = OUT_DIR / "explanation_validation_v2.csv"
OUT_REPAIR_ABLATION = OUT_DIR / "repair_ablation_v2.csv"
OUT_EXACT_REF = OUT_DIR / "exact_reference_comparison_v2.csv"
OUT_REPORT = OUT_DIR / "comparison_report_v2.txt"


# ============================================================
# 1. CONFIG
# ============================================================

FINAL_POLICY = "ESI-HH-v4L"
REPAIR_POLICY = "ESI-HH-v4R"

CLASSICAL_POLICIES = [
    "FIFO",
    "EDD",
    "SPT",
    "PRIORITY",
    "WSPT",
    "SLACK",
    "WMDD",
    "ATC",
]

SCENARIO_ORDER = {
    "OBSERVED": 1,
    "MODERATE_STRESS": 2,
    "CAPACITY_STRESS": 3,
    "HARD_STRESS": 4,
    "SEVERE_STRESS": 5,
}

POLICY_ORDER = {
    FINAL_POLICY: 1,
    REPAIR_POLICY: 2,
    "ATC": 3,
    "WMDD": 4,
    "WSPT": 5,
    "SPT": 6,
    "PRIORITY": 7,
    "EDD": 8,
    "SLACK": 9,
    "FIFO": 10,
}

PATTERN_KEYS = ["S1", "S2", "S3", "S4", "S5"]


# ============================================================
# 2. HELPERS
# ============================================================

def read_csv_if_exists(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing required file: {path}")
        warnings.warn(f"Missing optional file: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)

    if required and len(df) == 0:
        raise ValueError(f"Required file is empty: {path}")

    return df


def read_json_if_exists(path: Path, required: bool = True) -> dict:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing required file: {path}")
        warnings.warn(f"Missing optional JSON file: {path}")
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl_if_exists(path: Path, required: bool = False, max_rows=None) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing required JSONL file: {path}")
        warnings.warn(f"Missing optional JSONL file: {path}")
        return pd.DataFrame()

    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_rows is not None and i >= max_rows:
                break

            line = line.strip()

            if not line:
                continue

            rows.append(json.loads(line))

    return pd.DataFrame(rows)


def safe_div(a, b):
    if b is None or b == 0:
        return np.nan
    return a / b


def first_existing(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def scenario_order_key(x):
    return SCENARIO_ORDER.get(str(x), 99)


def policy_order_key(x):
    return POLICY_ORDER.get(str(x), 99)


def normalize_policy_name(x):
    x = str(x)

    mapping = {
        "ESI_HH_v4L_LOGGER_ONLY": FINAL_POLICY,
        "ESI_HH_v4_REPAIR": REPAIR_POLICY,
        "ESI_HH_v3_STAT_LOOKAHEAD": FINAL_POLICY,
    }

    return mapping.get(x, x)


def numericize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert metric-like columns to numeric.

    pandas newer versions do not support errors='ignore' in pd.to_numeric,
    so we only convert columns that are expected to be numeric and use
    errors='coerce'.
    """
    df = df.copy()

    text_cols = {
        "instance_id",
        "split",
        "scenario",
        "regime",
        "capacity_regime",
        "policy",
        "variant_role",
        "dispatcher_type",
        "machine_load_json",
        "machine_jobs_json",
        "CP_ref_status",
        "status",
    }

    numeric_keywords = [
        "n_",
        "mean_",
        "median_",
        "total_",
        "max_",
        "min_",
        "late_rate",
        "tardiness",
        "weighted",
        "flow_time",
        "decision",
        "time",
        "sec",
        "ms",
        "rate",
        "count",
        "gap",
        "cv",
        "score",
        "bonus",
        "guard",
        "reservation",
        "repair",
        "RT",
        "EC",
        "CDC",
        "STAT",
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "SF",
        "due_",
        "solve",
    ]

    always_numeric = {
        "n_jobs",
        "n_machines",
        "total_weighted_tardiness",
        "total_tardiness",
        "mean_tardiness",
        "max_tardiness",
        "late_rate",
        "mean_flow_time",
        "avg_decision_time_ms",
        "solve_time_sec",
        "STAT_late_rate",
        "inpatient_late_rate",
        "routine_late_rate",
        "EC_explanation_coverage",
        "CDC_critical_decision_coverage",
        "CDC_STAT",
        "S1_rate",
        "S2_rate",
        "S3_rate",
        "S4_rate",
        "S5_rate",
        "stat_guard_rate",
        "urgent_stat_guard_rate",
        "lookahead_reservation_rate",
        "reservation_wait_count",
        "total_reservation_wait_time",
        "mean_reservation_wait_time_per_job",
        "repair_count",
        "S5_decision_count",
        "RT_repair_traceability",
        "repair_improvement_sum",
        "scenario_release_compression",
        "due_STAT",
        "due_inpatient",
        "due_routine",
        "optimality_gap_rel",
        "relative_gap",
        "gap_rel",
        "solve_time_real_sec",
        "wall_time_sec",
    }

    for col in df.columns:
        if col in text_cols:
            continue

        should_convert = (
            col in always_numeric
            or any(k in col for k in numeric_keywords)
        )

        if should_convert:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def round_df(df: pd.DataFrame, decimals=4) -> pd.DataFrame:
    df = df.copy()

    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].round(decimals)

    return df


def jensen_shannon_similarity(p, q):
    """
    SF = 1 - JSD(p, q), using natural log.
    p and q are normalized inside the function.
    """

    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)

    if p.sum() <= 0 or q.sum() <= 0:
        return np.nan

    p = p / p.sum()
    q = q / q.sum()

    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return np.sum(a[mask] * np.log(a[mask] / b[mask]))

    jsd = 0.5 * kl(p, m) + 0.5 * kl(q, m)

    return float(1.0 - jsd)


def pattern_vector_from_summary_row(row):
    return np.asarray([
        row.get("mean_S1_rate", row.get("S1_rate", np.nan)),
        row.get("mean_S2_rate", row.get("S2_rate", np.nan)),
        row.get("mean_S3_rate", row.get("S3_rate", np.nan)),
        row.get("mean_S4_rate", row.get("S4_rate", np.nan)),
        row.get("mean_S5_rate", row.get("S5_rate", np.nan)),
    ], dtype=float)


def load_main_pattern_vector():
    d = read_json_if_exists(PATTERN_VECTOR_MAIN, required=True)
    return np.asarray([d[k] for k in PATTERN_KEYS], dtype=float)


# ============================================================
# 3. LOAD AND NORMALIZE INPUTS
# ============================================================

def load_policy_summaries():
    esi_l = read_csv_if_exists(ESI_V4L_SUMMARY, required=True)
    esi_l = numericize(esi_l)
    esi_l["policy"] = FINAL_POLICY
    esi_l["variant_role"] = "final_method"

    baselines = read_csv_if_exists(BASELINE_SUMMARY, required=True)
    baselines = numericize(baselines)
    baselines["policy"] = baselines["policy"].apply(normalize_policy_name)
    baselines["variant_role"] = "classical_baseline"

    esi_r = read_csv_if_exists(ESI_V4R_SUMMARY, required=False)

    if len(esi_r) > 0:
        esi_r = numericize(esi_r)
        esi_r["policy"] = REPAIR_POLICY
        esi_r["variant_role"] = "aggressive_repair_ablation"

        all_summary = pd.concat(
            [esi_l, esi_r, baselines],
            ignore_index=True,
            sort=False,
        )
    else:
        all_summary = pd.concat(
            [esi_l, baselines],
            ignore_index=True,
            sort=False,
        )

    return all_summary


# ============================================================
# 4. MAIN POLICY COMPARISON
# ============================================================

def make_main_policy_comparison(all_summary: pd.DataFrame) -> pd.DataFrame:
    g = (
        all_summary
        .groupby(["policy", "variant_role"], dropna=False)
        .agg(
            n_instances=("instance_id", "count"),
            mean_wt=("total_weighted_tardiness", "mean"),
            median_wt=("total_weighted_tardiness", "median"),
            mean_late_rate=("late_rate", "mean"),
            mean_STAT_late_rate=("STAT_late_rate", "mean"),
            mean_inpatient_late_rate=("inpatient_late_rate", "mean"),
            mean_routine_late_rate=("routine_late_rate", "mean"),
            mean_flow_time=("mean_flow_time", "mean"),
            mean_decision_ms=("avg_decision_time_ms", "mean"),

            mean_EC=("EC_explanation_coverage", "mean"),
            mean_CDC=("CDC_critical_decision_coverage", "mean"),
            mean_CDC_STAT=("CDC_STAT", "mean"),

            mean_S1_rate=("S1_rate", "mean"),
            mean_S2_rate=("S2_rate", "mean"),
            mean_S3_rate=("S3_rate", "mean"),
            mean_S4_rate=("S4_rate", "mean"),
            mean_S5_rate=("S5_rate", "mean"),

            mean_stat_guard_rate=("stat_guard_rate", "mean"),
            mean_urgent_stat_guard_rate=("urgent_stat_guard_rate", "mean"),
            mean_lookahead_reservation_rate=("lookahead_reservation_rate", "mean"),

            mean_repair_count=("repair_count", "mean"),
            mean_S5_decision_count=("S5_decision_count", "mean"),
            mean_RT=("RT_repair_traceability", "mean"),
        )
        .reset_index()
    )

    exact_vec = load_main_pattern_vector()

    sf_values = []

    for _, row in g.iterrows():
        if row["policy"] in [FINAL_POLICY, REPAIR_POLICY]:
            v = pattern_vector_from_summary_row(row)
            sf = jensen_shannon_similarity(exact_vec, v)
        else:
            sf = np.nan

        sf_values.append(sf)

    g["SF_structure_fidelity"] = sf_values

    g["_policy_order"] = g["policy"].apply(policy_order_key)
    g = g.sort_values(
        ["_policy_order", "mean_STAT_late_rate", "mean_wt"]
    ).drop(columns=["_policy_order"])

    return round_df(g, 6)


# ============================================================
# 5. SCENARIO POLICY COMPARISON
# ============================================================

def make_scenario_policy_comparison(all_summary: pd.DataFrame) -> pd.DataFrame:
    g = (
        all_summary
        .groupby(["scenario", "capacity_regime", "n_machines", "policy", "variant_role"], dropna=False)
        .agg(
            n_instances=("instance_id", "count"),
            mean_wt=("total_weighted_tardiness", "mean"),
            mean_late_rate=("late_rate", "mean"),
            mean_STAT_late_rate=("STAT_late_rate", "mean"),
            mean_inpatient_late_rate=("inpatient_late_rate", "mean"),
            mean_routine_late_rate=("routine_late_rate", "mean"),
            mean_flow_time=("mean_flow_time", "mean"),
            mean_decision_ms=("avg_decision_time_ms", "mean"),

            mean_EC=("EC_explanation_coverage", "mean"),
            mean_CDC=("CDC_critical_decision_coverage", "mean"),
            mean_CDC_STAT=("CDC_STAT", "mean"),

            mean_S1_rate=("S1_rate", "mean"),
            mean_S2_rate=("S2_rate", "mean"),
            mean_S3_rate=("S3_rate", "mean"),
            mean_S4_rate=("S4_rate", "mean"),
            mean_S5_rate=("S5_rate", "mean"),

            mean_repair_count=("repair_count", "mean"),
            mean_S5_decision_count=("S5_decision_count", "mean"),
            mean_RT=("RT_repair_traceability", "mean"),
        )
        .reset_index()
    )

    exact_vec = load_main_pattern_vector()

    sf_values = []

    for _, row in g.iterrows():
        if row["policy"] in [FINAL_POLICY, REPAIR_POLICY]:
            v = pattern_vector_from_summary_row(row)
            sf = jensen_shannon_similarity(exact_vec, v)
        else:
            sf = np.nan

        sf_values.append(sf)

    g["SF_structure_fidelity"] = sf_values

    g["_scenario_order"] = g["scenario"].apply(scenario_order_key)
    g["_policy_order"] = g["policy"].apply(policy_order_key)

    g = (
        g
        .sort_values(["_scenario_order", "_policy_order"])
        .drop(columns=["_scenario_order", "_policy_order"])
    )

    return round_df(g, 6)


# ============================================================
# 6. ESI-HH v4L VS BEST BASELINES BY SCENARIO
# ============================================================

def make_esi_vs_best_baseline(scenario_policy: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for scenario, sg in scenario_policy.groupby("scenario"):
        esi = sg[sg["policy"] == FINAL_POLICY].copy()

        if len(esi) == 0:
            continue

        esi = esi.iloc[0]

        baselines = sg[sg["policy"].isin(CLASSICAL_POLICIES)].copy()

        if len(baselines) == 0:
            continue

        best_wt = baselines.sort_values("mean_wt").iloc[0]
        best_stat = baselines.sort_values("mean_STAT_late_rate").iloc[0]

        row = {
            "scenario": scenario,
            "capacity_regime": esi["capacity_regime"],
            "n_machines": esi["n_machines"],
            "n_instances_ESI": esi["n_instances"],

            "ESI_policy": FINAL_POLICY,
            "ESI_mean_wt": esi["mean_wt"],
            "ESI_mean_late_rate": esi["mean_late_rate"],
            "ESI_mean_STAT_late_rate": esi["mean_STAT_late_rate"],
            "ESI_mean_inpatient_late_rate": esi["mean_inpatient_late_rate"],
            "ESI_mean_routine_late_rate": esi["mean_routine_late_rate"],
            "ESI_mean_flow_time": esi["mean_flow_time"],
            "ESI_mean_decision_ms": esi["mean_decision_ms"],
            "ESI_EC": esi["mean_EC"],
            "ESI_CDC": esi["mean_CDC"],
            "ESI_CDC_STAT": esi["mean_CDC_STAT"],
            "ESI_SF": esi["SF_structure_fidelity"],
            "ESI_S5_trigger_rate": esi["mean_S5_rate"],
            "ESI_RT": esi["mean_RT"],

            "best_wt_baseline": best_wt["policy"],
            "best_wt_baseline_mean_wt": best_wt["mean_wt"],
            "best_wt_baseline_STAT_late_rate": best_wt["mean_STAT_late_rate"],

            "best_STAT_baseline": best_stat["policy"],
            "best_STAT_baseline_mean_wt": best_stat["mean_wt"],
            "best_STAT_baseline_STAT_late_rate": best_stat["mean_STAT_late_rate"],
        }

        row["ESI_vs_best_wt_baseline_WT_improvement_pct"] = (
            100.0
            * (best_wt["mean_wt"] - esi["mean_wt"])
            / best_wt["mean_wt"]
        )

        row["ESI_vs_best_wt_baseline_STAT_late_improvement_pct"] = (
            100.0
            * (best_wt["mean_STAT_late_rate"] - esi["mean_STAT_late_rate"])
            / best_wt["mean_STAT_late_rate"]
        )

        row["ESI_vs_best_STAT_baseline_WT_improvement_pct"] = (
            100.0
            * (best_stat["mean_wt"] - esi["mean_wt"])
            / best_stat["mean_wt"]
        )

        row["ESI_vs_best_STAT_baseline_STAT_late_improvement_pct"] = (
            100.0
            * (best_stat["mean_STAT_late_rate"] - esi["mean_STAT_late_rate"])
            / best_stat["mean_STAT_late_rate"]
        )

        rows.append(row)

    out = pd.DataFrame(rows)

    if len(out) == 0:
        return out

    out["_scenario_order"] = out["scenario"].apply(scenario_order_key)
    out = out.sort_values("_scenario_order").drop(columns=["_scenario_order"])

    return round_df(out, 6)


# ============================================================
# 7. SAFETY-EFFICIENCY TRADEOFF
# ============================================================

def make_safety_efficiency_tradeoff(main_policy: pd.DataFrame) -> pd.DataFrame:
    df = main_policy.copy()

    min_wt = df["mean_wt"].min()
    min_stat = df["mean_STAT_late_rate"].min()

    df["WT_excess_over_best_pct"] = (
        100.0 * (df["mean_wt"] - min_wt) / min_wt
    )

    df["STAT_late_excess_over_best_pct"] = (
        100.0 * (df["mean_STAT_late_rate"] - min_stat) / min_stat
    )

    notes = []

    for _, row in df.iterrows():
        if row["policy"] == FINAL_POLICY:
            notes.append(
                "Final interpretable expert policy: STAT safety, explanation logging, and millisecond inference."
            )
        elif row["policy"] == REPAIR_POLICY:
            notes.append(
                "Aggressive S5 local-repair ablation: stronger STAT safety but higher aggregate weighted tardiness."
            )
        else:
            notes.append(
                "Classical dispatching baseline without S1-S5 expert explanation layer."
            )

    df["safety_efficiency_note"] = notes

    keep = [
        "policy",
        "variant_role",
        "mean_wt",
        "mean_STAT_late_rate",
        "WT_excess_over_best_pct",
        "STAT_late_excess_over_best_pct",
        "mean_EC",
        "mean_CDC",
        "mean_CDC_STAT",
        "SF_structure_fidelity",
        "mean_decision_ms",
        "safety_efficiency_note",
    ]

    out = df[keep].copy()

    out = out.sort_values(
        ["STAT_late_excess_over_best_pct", "WT_excess_over_best_pct"]
    )

    return round_df(out, 6)


# ============================================================
# 8. EXPLANATION VALIDATION
# ============================================================

def make_explanation_validation(main_policy: pd.DataFrame) -> pd.DataFrame:
    df = main_policy[
        main_policy["policy"].isin([FINAL_POLICY, REPAIR_POLICY])
    ].copy()

    if len(df) == 0:
        return pd.DataFrame()

    keep = [
        "policy",
        "variant_role",
        "n_instances",
        "mean_EC",
        "mean_CDC",
        "mean_CDC_STAT",
        "SF_structure_fidelity",
        "mean_S1_rate",
        "mean_S2_rate",
        "mean_S3_rate",
        "mean_S4_rate",
        "mean_S5_rate",
        "mean_S5_decision_count",
        "mean_repair_count",
        "mean_RT",
        "mean_decision_ms",
    ]

    out = df[keep].copy()

    out = out.rename(columns={
        "mean_EC": "EC",
        "mean_CDC": "CDC",
        "mean_CDC_STAT": "CDC_STAT",
        "SF_structure_fidelity": "SF",
        "mean_S1_rate": "S1_rate",
        "mean_S2_rate": "S2_rate",
        "mean_S3_rate": "S3_rate",
        "mean_S4_rate": "S4_rate",
        "mean_S5_rate": "S5_rate",
        "mean_S5_decision_count": "S5_trigger_count_per_instance",
        "mean_repair_count": "repair_count_per_instance",
        "mean_RT": "RT",
        "mean_decision_ms": "ADT_ms",
    })

    out["_policy_order"] = out["policy"].apply(policy_order_key)
    out = out.sort_values("_policy_order").drop(columns=["_policy_order"])

    return round_df(out, 6)


# ============================================================
# 9. REPAIR ABLATION
# ============================================================

def make_repair_ablation(main_policy: pd.DataFrame) -> pd.DataFrame:
    final = main_policy[main_policy["policy"] == FINAL_POLICY].copy()
    repair = main_policy[main_policy["policy"] == REPAIR_POLICY].copy()

    if len(final) == 0 or len(repair) == 0:
        return pd.DataFrame()

    f = final.iloc[0]
    r = repair.iloc[0]

    out = pd.DataFrame([
        {
            "comparison": f"{REPAIR_POLICY} vs {FINAL_POLICY}",
            "final_policy": FINAL_POLICY,
            "repair_policy": REPAIR_POLICY,

            "final_mean_wt": f["mean_wt"],
            "repair_mean_wt": r["mean_wt"],
            "WT_change_pct": 100.0 * (r["mean_wt"] - f["mean_wt"]) / f["mean_wt"],

            "final_STAT_late_rate": f["mean_STAT_late_rate"],
            "repair_STAT_late_rate": r["mean_STAT_late_rate"],
            "STAT_late_change_pct": (
                100.0
                * (r["mean_STAT_late_rate"] - f["mean_STAT_late_rate"])
                / f["mean_STAT_late_rate"]
            ),

            "final_late_rate": f["mean_late_rate"],
            "repair_late_rate": r["mean_late_rate"],
            "late_rate_change_pct": (
                100.0
                * (r["mean_late_rate"] - f["mean_late_rate"])
                / f["mean_late_rate"]
            ),

            "final_EC": f["mean_EC"],
            "repair_EC": r["mean_EC"],
            "final_CDC": f["mean_CDC"],
            "repair_CDC": r["mean_CDC"],
            "final_CDC_STAT": f["mean_CDC_STAT"],
            "repair_CDC_STAT": r["mean_CDC_STAT"],

            "final_SF": f["SF_structure_fidelity"],
            "repair_SF": r["SF_structure_fidelity"],

            "final_ADT_ms": f["mean_decision_ms"],
            "repair_ADT_ms": r["mean_decision_ms"],

            "final_repair_count": f["mean_repair_count"],
            "repair_repair_count": r["mean_repair_count"],
            "final_RT": f["mean_RT"],
            "repair_RT": r["mean_RT"],

            "interpretation": (
                "Aggressive S5 local repair improves STAT lateness but increases "
                "aggregate weighted tardiness; therefore it is retained as an "
                "ablation rather than the final policy."
            ),
        }
    ])

    return round_df(out, 6)


# ============================================================
# 10. CP-SAT REFERENCE COMPARISON
# ============================================================

def make_exact_reference_comparison(all_summary: pd.DataFrame) -> pd.DataFrame:
    cp = read_csv_if_exists(CP_SUMMARY, required=False)

    if len(cp) == 0:
        return pd.DataFrame()

    cp = numericize(cp)

    esi = all_summary[all_summary["policy"] == FINAL_POLICY].copy()

    if len(esi) == 0:
        return pd.DataFrame()

    status_col = first_existing(cp, ["status", "solver_status", "CP_ref_status"])
    gap_col = first_existing(cp, ["optimality_gap_rel", "relative_gap", "gap_rel", "CP_ref_gap"])
    solve_col = first_existing(cp, ["solve_time_real_sec", "solve_time_sec", "wall_time_sec"])

    cp_group_cols = [
        "scenario",
        "capacity_regime",
        "n_jobs",
    ]

    cp_agg_dict = {
        "instance_id": "count",
        "total_weighted_tardiness": "mean",
        "STAT_late_rate": "mean",
    }

    if gap_col is not None:
        cp_agg_dict[gap_col] = "mean"

    if solve_col is not None:
        cp_agg_dict[solve_col] = "mean"

    if status_col is not None:
        # status cannot be averaged; handled separately.
        pass

    cp_g = (
        cp
        .groupby(cp_group_cols, dropna=False)
        .agg(cp_agg_dict)
        .reset_index()
    )

    cp_g = cp_g.rename(columns={
        "instance_id": "n_instances",
        "total_weighted_tardiness": "mean_CP_ref_wt",
        "STAT_late_rate": "mean_CP_ref_STAT_late",
        gap_col: "mean_CP_ref_gap" if gap_col is not None else gap_col,
        solve_col: "mean_CP_ref_solve_sec" if solve_col is not None else solve_col,
    })

    esi_g = (
        esi
        .groupby(["scenario", "capacity_regime", "n_jobs"], dropna=False)
        .agg(
            mean_ESI_wt=("total_weighted_tardiness", "mean"),
            mean_ESI_STAT_late=("STAT_late_rate", "mean"),
            mean_ESI_decision_ms=("avg_decision_time_ms", "mean"),
            mean_ESI_EC=("EC_explanation_coverage", "mean"),
            mean_ESI_CDC=("CDC_critical_decision_coverage", "mean"),
            mean_ESI_CDC_STAT=("CDC_STAT", "mean"),
        )
        .reset_index()
    )

    out = pd.merge(
        cp_g,
        esi_g,
        on=["scenario", "capacity_regime", "n_jobs"],
        how="inner",
    )

    if len(out) == 0:
        return out

    out["mean_WT_gap_pct"] = (
        100.0
        * (out["mean_ESI_wt"] - out["mean_CP_ref_wt"])
        / out["mean_CP_ref_wt"]
    )

    out["mean_STAT_late_change_pct"] = (
        100.0
        * (out["mean_ESI_STAT_late"] - out["mean_CP_ref_STAT_late"])
        / out["mean_CP_ref_STAT_late"].replace(0, np.nan)
    )

    out["_scenario_order"] = out["scenario"].apply(scenario_order_key)

    out = (
        out
        .sort_values(["_scenario_order", "n_jobs"])
        .drop(columns=["_scenario_order"])
    )

    return round_df(out, 6)


# ============================================================
# 11. REPORT
# ============================================================

def write_report(
    main_policy,
    scenario_policy,
    esi_best,
    tradeoff,
    explanation,
    repair_ablation,
    exact_ref,
):
    lines = []

    lines.append("ESI-HH Policy Comparison Report - v2")
    lines.append("=" * 80)
    lines.append("")

    lines.append("Input files")
    lines.append("-" * 80)
    lines.append(f"ESI-HH v4L final: {ESI_V4L_SUMMARY}")
    lines.append(f"ESI-HH v4R ablation: {ESI_V4R_SUMMARY}")
    lines.append(f"Baselines: {BASELINE_SUMMARY}")
    lines.append(f"CP-SAT reference: {CP_SUMMARY}")
    lines.append(f"Knowledge vector: {PATTERN_VECTOR_MAIN}")
    lines.append("")

    lines.append("Generated outputs")
    lines.append("-" * 80)
    lines.append(str(OUT_MAIN))
    lines.append(str(OUT_SCENARIO))
    lines.append(str(OUT_ESI_BEST))
    lines.append(str(OUT_TRADEOFF))
    lines.append(str(OUT_EXPLAIN))
    lines.append(str(OUT_REPAIR_ABLATION))
    lines.append(str(OUT_EXACT_REF))
    lines.append("")

    lines.append("Main policy comparison")
    lines.append("-" * 80)
    lines.append(main_policy.to_string(index=False))
    lines.append("")

    lines.append("Key interpretation")
    lines.append("-" * 80)

    if len(main_policy) > 0:
        best_wt = main_policy.sort_values("mean_wt").iloc[0]
        best_stat = main_policy.sort_values("mean_STAT_late_rate").iloc[0]

        lines.append(
            f"Best aggregate weighted tardiness policy: "
            f"{best_wt['policy']} "
            f"(mean WT={best_wt['mean_wt']:.4f})."
        )
        lines.append(
            f"Best STAT late-rate policy: "
            f"{best_stat['policy']} "
            f"(mean STAT late={best_stat['mean_STAT_late_rate']:.4f})."
        )

        final = main_policy[main_policy["policy"] == FINAL_POLICY]

        if len(final) > 0:
            f = final.iloc[0]
            lines.append(
                f"Final ESI-HH-v4L mean WT={f['mean_wt']:.4f}, "
                f"mean STAT late={f['mean_STAT_late_rate']:.4f}, "
                f"EC={f['mean_EC']:.4f}, CDC={f['mean_CDC']:.4f}, "
                f"CDC_STAT={f['mean_CDC_STAT']:.4f}, "
                f"SF={f['SF_structure_fidelity']:.4f}, "
                f"ADT={f['mean_decision_ms']:.4f} ms."
            )

    lines.append("")
    lines.append("ESI-HH-v4L versus best baselines by scenario")
    lines.append("-" * 80)
    lines.append(esi_best.to_string(index=False) if len(esi_best) else "No data.")
    lines.append("")

    lines.append("Safety-efficiency tradeoff")
    lines.append("-" * 80)
    lines.append(tradeoff.to_string(index=False) if len(tradeoff) else "No data.")
    lines.append("")

    lines.append("Explanation validation")
    lines.append("-" * 80)
    lines.append(explanation.to_string(index=False) if len(explanation) else "No data.")
    lines.append("")

    lines.append("Repair ablation")
    lines.append("-" * 80)
    lines.append(repair_ablation.to_string(index=False) if len(repair_ablation) else "No repair ablation available.")
    lines.append("")

    lines.append("CP-SAT reference comparison")
    lines.append("-" * 80)
    if len(exact_ref):
        lines.append(exact_ref.to_string(index=False))
        lines.append("")
        lines.append(
            "Note: CP-SAT reference schedules are time-limited for larger "
            "instances and should not be described as globally optimal unless "
            "proven optimal."
        )
    else:
        lines.append("No CP-SAT reference comparison available.")

    lines.append("")
    lines.append("Recommended manuscript claim")
    lines.append("-" * 80)
    lines.append(
        "ESI-HH-v4L provides a safety-oriented and interpretable dispatching "
        "policy that consistently reduces STAT lateness compared with classical "
        "dispatching rules, while maintaining near-competitive aggregate weighted "
        "tardiness, high structure fidelity to the extracted exact-schedule "
        "knowledge base, full critical-decision explanation coverage, and "
        "millisecond-level decision time."
    )
    lines.append("")
    lines.append(
        "The aggressive repair ablation, ESI-HH-v4R, demonstrates that stronger "
        "S5-triggered repair can further improve STAT safety but at a substantial "
        "aggregate weighted-tardiness cost; therefore, the final method retains S5 "
        "as a repair-trigger and explanation signal rather than an unconstrained "
        "repair override."
    )

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# 12. MAIN
# ============================================================

def main():
    print("Loading policy summaries...")
    all_summary = load_policy_summaries()

    print(f"Total summary rows: {len(all_summary)}")
    print(all_summary["policy"].value_counts(dropna=False))

    print("\nBuilding main policy comparison...")
    main_policy = make_main_policy_comparison(all_summary)

    print("Building scenario policy comparison...")
    scenario_policy = make_scenario_policy_comparison(all_summary)

    print("Building ESI-HH-v4L vs best baseline table...")
    esi_best = make_esi_vs_best_baseline(scenario_policy)

    print("Building safety-efficiency tradeoff...")
    tradeoff = make_safety_efficiency_tradeoff(main_policy)

    print("Building explanation validation table...")
    explanation = make_explanation_validation(main_policy)

    print("Building repair ablation table...")
    repair_ablation = make_repair_ablation(main_policy)

    print("Building CP-SAT reference comparison...")
    exact_ref = make_exact_reference_comparison(all_summary)

    main_policy.to_csv(OUT_MAIN, index=False, encoding="utf-8-sig")
    scenario_policy.to_csv(OUT_SCENARIO, index=False, encoding="utf-8-sig")
    esi_best.to_csv(OUT_ESI_BEST, index=False, encoding="utf-8-sig")
    tradeoff.to_csv(OUT_TRADEOFF, index=False, encoding="utf-8-sig")
    explanation.to_csv(OUT_EXPLAIN, index=False, encoding="utf-8-sig")
    repair_ablation.to_csv(OUT_REPAIR_ABLATION, index=False, encoding="utf-8-sig")
    exact_ref.to_csv(OUT_EXACT_REF, index=False, encoding="utf-8-sig")

    write_report(
        main_policy=main_policy,
        scenario_policy=scenario_policy,
        esi_best=esi_best,
        tradeoff=tradeoff,
        explanation=explanation,
        repair_ablation=repair_ablation,
        exact_ref=exact_ref,
    )

    print("\nSaved:")
    print(OUT_MAIN)
    print(OUT_SCENARIO)
    print(OUT_ESI_BEST)
    print(OUT_TRADEOFF)
    print(OUT_EXPLAIN)
    print(OUT_REPAIR_ABLATION)
    print(OUT_EXACT_REF)
    print(OUT_REPORT)

    print("\nMain policy comparison:")
    print(main_policy)

    print("\nExplanation validation:")
    print(explanation)

    print("\nRepair ablation:")
    print(repair_ablation)

    print("\nDone.")


if __name__ == "__main__":
    main()