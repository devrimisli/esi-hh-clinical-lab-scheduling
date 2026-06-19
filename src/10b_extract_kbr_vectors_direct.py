# -*- coding: utf-8 -*-
"""
10b_extract_kbr_vectors_direct.py

Direct KBR pattern-vector extractor.

Purpose:
Bypass 05_extract_expert_patterns.py for KBR branches and directly create:

outputs/patterns_v4_mild/
    pattern_vector_mild.json
    patterns.json
    pattern_summary.csv
    critical_coverage_summary.csv
    pattern_alarm_report.txt

outputs/patterns_v4_strong/
    pattern_vector_strong.json
    patterns.json
    pattern_summary.csv
    critical_coverage_summary.csv
    pattern_alarm_report.txt

Inputs:
outputs/kbr_inputs/exact_knowledge_OPTIMAL_jobs_mild.csv
outputs/kbr_inputs/exact_knowledge_OPTIMAL_jobs_strong.csv

The definitions follow the locked S1-S5 extraction logic used for the main
knowledge base.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


# ============================================================
# 0. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUTS = {
    "mild": ROOT / "outputs" / "kbr_inputs" / "exact_knowledge_OPTIMAL_jobs_mild.csv",
    "strong": ROOT / "outputs" / "kbr_inputs" / "exact_knowledge_OPTIMAL_jobs_strong.csv",
}

OUT_DIRS = {
    "mild": ROOT / "outputs" / "patterns_v4_mild",
    "strong": ROOT / "outputs" / "patterns_v4_strong",
}

for d in OUT_DIRS.values():
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. CONFIG
# ============================================================

PATTERN_KEYS = ["S1", "S2", "S3", "S4", "S5"]

THETA_1 = 1.5
THETA_2 = 1.5
THETA_3 = 1.25
THETA_4 = 0.5
THETA_5 = 2.0

HIGH_PRIORITY_WEIGHT_QUANTILE = 0.80
HIGH_PRIORITY_CLASSES = {"STAT"}

EPS = 1e-9


# ============================================================
# 2. HELPERS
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


def write_json(path: Path, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )


def norm_priority_class(x):
    x = str(x).strip()
    low = x.lower()

    if low in ["stat", "acil", "urgent", "emergency"]:
        return "STAT"

    if low in ["inpatient", "yatan"]:
        return "inpatient"

    if low in ["routine", "ayaktan"]:
        return "routine"

    return x


def is_stat(row):
    return str(row["priority_class"]) == "STAT"


def is_high_priority(row, w_high):
    if str(row["priority_class"]) in HIGH_PRIORITY_CLASSES:
        return True

    return float(row["priority_weight"]) >= float(w_high)


def compute_slack(row, t):
    return float(row["due_date"]) - float(t) - float(row["processing_time"])


def parse_machines(x):
    if pd.isna(x):
        return []

    if isinstance(x, list):
        return x

    s = str(x)

    if "|" in s:
        return [z.strip() for z in s.split("|") if z.strip()]

    if "," in s:
        return [z.strip() for z in s.split(",") if z.strip()]

    if s.strip():
        return [s.strip()]

    return []


def machine_loads_at_time(scheduled_rows, machines, t):
    loads = {m: 0.0 for m in machines}

    for r in scheduled_rows:
        m = r.get("assigned_machine")

        if m not in loads:
            loads[m] = 0.0

        if float(r["start_time"]) < t and float(r["completion_time"]) > t:
            loads[m] += float(r["completion_time"]) - float(t)

    return loads


def selected_machine_is_least_loaded(loads, selected_machine, compatible):
    if not compatible:
        compatible = list(loads.keys())

    compatible = [m for m in compatible if m in loads]

    if not compatible:
        return False

    selected_load = loads.get(selected_machine, np.inf)
    min_load = min(loads[m] for m in compatible)

    return selected_load <= min_load + EPS


def active_patterns_from_flags(flags):
    out = []

    if flags["S1"]:
        out.append("S1")
    if flags["S2"]:
        out.append("S2")
    if flags["S3"]:
        out.append("S3")
    if flags["S4"]:
        out.append("S4")
    if flags["S5"]:
        out.append("S5")

    return out


# ============================================================
# 3. CORE EXTRACTION
# ============================================================

def compute_features_for_decision(
    selected,
    queue,
    scheduled_rows,
    machines,
    t,
    pbar,
    w_high,
):
    slack = compute_slack(selected, t)

    high_priority = is_high_priority(selected, w_high)
    stat_flag = is_stat(selected)
    critical = bool(stat_flag or slack <= pbar)

    max_queue_weight = max(float(q["priority_weight"]) for q in queue)
    selected_has_max_queue_priority = int(
        float(selected["priority_weight"]) >= max_queue_weight
    )

    # S1
    S1_priority_class_reason = int(
        high_priority and selected_has_max_queue_priority
    )

    S1_slack_urgency_reason = int(
        high_priority and slack <= THETA_1 * pbar
    )

    S1 = int(S1_priority_class_reason or S1_slack_urgency_reason)

    # S2
    alternatives = [
        q for q in queue
        if int(q["job_index"]) != int(selected["job_index"])
    ]

    if alternatives:
        min_alt_p = min(float(q["processing_time"]) for q in alternatives)
    else:
        min_alt_p = float(pbar)

    S2_near_due_reason = int(
        slack > 0 and slack <= THETA_2 * pbar
    )

    S2_delay_crossing_reason = int(
        slack > 0 and (slack - min_alt_p) <= 0
    )

    S2_tardiness_containment_reason = int(slack <= 0)

    S2 = int(
        S2_near_due_reason
        or S2_delay_crossing_reason
        or S2_tardiness_containment_reason
    )

    # S3
    selected_machine = str(selected["assigned_machine"])
    compatible = parse_machines(selected.get("compatible_machines", ""))

    loads = machine_loads_at_time(
        scheduled_rows=scheduled_rows,
        machines=machines,
        t=t,
    )

    load_values = list(loads.values()) if loads else [0.0]

    mean_load = float(np.mean(load_values))
    max_load = float(np.max(load_values))
    min_load = float(np.min(load_values))
    load_imbalance = max_load / (mean_load + EPS) if mean_load > 0 else 0.0

    least_loaded = selected_machine_is_least_loaded(
        loads=loads,
        selected_machine=selected_machine,
        compatible=compatible,
    )

    S3 = int(load_imbalance >= THETA_3 and least_loaded)

    # S4
    lower_priority = [
        q for q in queue
        if int(q["job_index"]) != int(selected["job_index"])
        and float(q["priority_weight"]) < float(selected["priority_weight"])
    ]

    if lower_priority:
        lower_min_p = min(float(q["processing_time"]) for q in lower_priority)
    else:
        lower_min_p = np.nan

    S4 = int(
        len(lower_priority) > 0
        and slack > 0
        and (slack - lower_min_p) <= THETA_4 * pbar
    )

    # S5
    queue_size = len(queue)
    n_machines = max(1, len(machines))

    S5 = int(queue_size >= THETA_5 * n_machines)

    active = active_patterns_from_flags({
        "S1": S1,
        "S2": S2,
        "S3": S3,
        "S4": S4,
        "S5": S5,
    })

    any_pattern = int(len(active) > 0)
    critical_explained = int(critical and any([S1, S2, S4, S5]))
    stat_explained = int(stat_flag and any([S1, S4]))

    return {
        "S1": S1,
        "S2": S2,
        "S3": S3,
        "S4": S4,
        "S5": S5,

        "S1_priority_class_reason": S1_priority_class_reason,
        "S1_slack_urgency_reason": S1_slack_urgency_reason,
        "S2_near_due_reason": S2_near_due_reason,
        "S2_delay_crossing_reason": S2_delay_crossing_reason,
        "S2_tardiness_containment_reason": S2_tardiness_containment_reason,

        "slack_at_dispatch": slack,
        "queue_size": queue_size,
        "load_imbalance": load_imbalance,
        "selected_machine_least_loaded": int(least_loaded),

        "is_STAT": int(stat_flag),
        "is_critical": int(critical),
        "any_pattern_active": any_pattern,
        "critical_explained": critical_explained,
        "stat_explained": stat_explained,
        "active_patterns": "|".join(active),
    }


def extract_patterns(df):
    df = df.copy()

    required = [
        "instance_id",
        "job_index",
        "priority_class",
        "priority_weight",
        "release_time",
        "processing_time",
        "due_date",
        "assigned_machine",
        "start_time",
        "completion_time",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["priority_class"] = df["priority_class"].apply(norm_priority_class)

    for c in [
        "job_index",
        "priority_weight",
        "release_time",
        "processing_time",
        "due_date",
        "start_time",
        "completion_time",
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(
        subset=[
            "job_index",
            "priority_weight",
            "release_time",
            "processing_time",
            "due_date",
            "start_time",
            "completion_time",
        ]
    ).copy()

    decision_rows = []

    for instance_id, g in df.groupby("instance_id", sort=False):
        g = g.copy()

        if "is_proven_optimal" in g.columns:
            # keep only proven optimal if column exists and has boolean/int values
            vals = set(g["is_proven_optimal"].dropna().astype(str).str.lower().unique())

            if vals and vals.issubset({"true", "false", "1", "0"}):
                g = g[g["is_proven_optimal"].astype(str).str.lower().isin(["true", "1"])].copy()

        if len(g) == 0:
            continue

        g = g.sort_values(
            ["start_time", "completion_time", "assigned_machine", "job_index"]
        ).reset_index(drop=True)

        pbar = float(g["processing_time"].mean())
        w_high = float(g["priority_weight"].quantile(HIGH_PRIORITY_WEIGHT_QUANTILE))

        if "n_machines" in g.columns:
            n_machines = int(g["n_machines"].iloc[0])
        else:
            n_machines = g["assigned_machine"].nunique()

        machines = sorted(g["assigned_machine"].astype(str).unique().tolist())

        if len(machines) < n_machines:
            for i in range(len(machines), n_machines):
                machines.append(f"M{i + 1}")

        unscheduled = {
            int(row["job_index"]): row.to_dict()
            for _, row in g.iterrows()
        }

        scheduled_rows = []

        for _, selected_row in g.iterrows():
            selected = selected_row.to_dict()

            j_idx = int(selected["job_index"])
            t = float(selected["start_time"])

            if j_idx not in unscheduled:
                continue

            queue = [
                row for row in unscheduled.values()
                if float(row["release_time"]) <= t + EPS
            ]

            if not queue:
                queue = [selected]

            features = compute_features_for_decision(
                selected=selected,
                queue=queue,
                scheduled_rows=scheduled_rows,
                machines=machines,
                t=t,
                pbar=pbar,
                w_high=w_high,
            )

            out = {
                "instance_id": instance_id,
                "scenario": selected.get("scenario", ""),
                "regime": selected.get("regime", selected.get("scenario", "")),
                "capacity_regime": selected.get("capacity_regime", ""),
                "split": selected.get("split", ""),
                "n_machines": n_machines,
                "job_index": j_idx,
                "job_id": selected.get("job_id", ""),
                "priority_class": selected.get("priority_class", ""),
                "priority_weight": float(selected["priority_weight"]),
                "release_time": float(selected["release_time"]),
                "processing_time": float(selected["processing_time"]),
                "due_date": float(selected["due_date"]),
                "assigned_machine": selected.get("assigned_machine", ""),
                "start_time": float(selected["start_time"]),
                "completion_time": float(selected["completion_time"]),
            }

            out.update(features)
            decision_rows.append(out)

            scheduled_rows.append(selected)
            del unscheduled[j_idx]

    return pd.DataFrame(decision_rows)


# ============================================================
# 4. SUMMARY WRITERS
# ============================================================

def make_pattern_summary(decisions):
    n = len(decisions)

    rows = []

    pattern_names = {
        "S1": "Priority-slack protection",
        "S2": "Due-risk / tardiness-containment avoidance",
        "S3": "Congestion-aware assignment",
        "S4": "Slack-sacrifice prevention",
        "S5": "Burst-window family repair trigger",
    }

    for s in PATTERN_KEYS:
        rows.append({
            "pattern": s,
            "name": pattern_names[s],
            "trigger_count": int(decisions[s].sum()) if n else 0,
            "activation_rate": float(decisions[s].mean()) if n else np.nan,
        })

    return pd.DataFrame(rows)


def make_critical_coverage(decisions):
    n = len(decisions)

    if n == 0:
        return pd.DataFrame([{
            "n_decisions": 0,
            "n_instances": 0,
            "n_critical_decisions": 0,
            "n_STAT_decisions": 0,
            "EC": np.nan,
            "CDC": np.nan,
            "CDC_STAT": np.nan,
        }])

    critical = decisions[decisions["is_critical"] == 1]
    stat = decisions[decisions["is_STAT"] == 1]

    return pd.DataFrame([{
        "n_decisions": int(n),
        "n_instances": int(decisions["instance_id"].nunique()),
        "n_critical_decisions": int(len(critical)),
        "n_STAT_decisions": int(len(stat)),
        "EC": float(decisions["any_pattern_active"].mean()),
        "CDC": float(critical["critical_explained"].mean()) if len(critical) else np.nan,
        "CDC_STAT": float(stat["stat_explained"].mean()) if len(stat) else np.nan,
    }])


def make_patterns_json(label, decisions, pattern_summary, critical_coverage):
    coverage_row = critical_coverage.iloc[0].to_dict()

    pattern_map = {}

    for _, row in pattern_summary.iterrows():
        s = row["pattern"]

        pattern_map[s] = {
            "name": row["name"],
            "trigger_count": int(row["trigger_count"]),
            "activation_rate": float(row["activation_rate"]),
        }

    out = {
        "version": "S1-S5-kbr-direct-v1",
        "label": label,
        "source": "KBR_WEIGHT_PERTURBED_OPTIMAL_TRACE",
        "counts": {
            "n_decisions": int(coverage_row["n_decisions"]),
            "n_instances": int(coverage_row["n_instances"]),
            "n_critical_decisions": int(coverage_row["n_critical_decisions"]),
            "n_STAT_decisions": int(coverage_row["n_STAT_decisions"]),
        },
        "coverage": {
            "EC": float(coverage_row["EC"]),
            "CDC": float(coverage_row["CDC"]),
            "CDC_STAT": float(coverage_row["CDC_STAT"]),
        },
        "patterns": pattern_map,
        "definitions": {
            "S1": "Priority-slack protection",
            "S2": "Due-risk / tardiness-containment avoidance",
            "S3": "Congestion-aware assignment",
            "S4": "Slack-sacrifice prevention",
            "S5": "Burst-window family repair trigger",
        },
        "thresholds": {
            "theta1": THETA_1,
            "theta2": THETA_2,
            "theta3": THETA_3,
            "theta4": THETA_4,
            "theta5": THETA_5,
            "high_priority_weight_quantile": HIGH_PRIORITY_WEIGHT_QUANTILE,
        },
        "note": (
            "This KBR-direct extractor evaluates pattern-vector stability under "
            "priority-weight perturbations using the same optimal trace order."
        ),
    }

    return out


def write_alarm_report(label, out_dir, input_path, decisions, pattern_summary, critical_coverage):
    cov = critical_coverage.iloc[0]

    lines = []

    lines.append(f"KBR Direct Pattern Extraction Report - {label}")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Input: {input_path}")
    lines.append(f"Output: {out_dir}")
    lines.append("")
    lines.append("Counts")
    lines.append("-" * 80)
    lines.append(f"Total decisions: {int(cov['n_decisions'])}")
    lines.append(f"Total instances: {int(cov['n_instances'])}")
    lines.append(f"Critical decisions: {int(cov['n_critical_decisions'])}")
    lines.append(f"STAT decisions: {int(cov['n_STAT_decisions'])}")
    lines.append("")
    lines.append("Coverage")
    lines.append("-" * 80)
    lines.append(f"EC: {cov['EC']:.4f}")
    lines.append(f"CDC: {cov['CDC']:.4f}")
    lines.append(f"CDC_STAT: {cov['CDC_STAT']:.4f}")
    lines.append("")
    lines.append("Pattern rates")
    lines.append("-" * 80)

    for _, row in pattern_summary.iterrows():
        lines.append(
            f"{row['pattern']} | {row['name']} | "
            f"rate={row['activation_rate']:.4f} | "
            f"count={int(row['trigger_count'])}"
        )

    lines.append("")
    lines.append("Notes")
    lines.append("-" * 80)
    lines.append(
        "This file was generated by 10b_extract_kbr_vectors_direct.py, bypassing "
        "05_extract_expert_patterns.py for KBR branch extraction."
    )

    with open(out_dir / "pattern_alarm_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_outputs(label, input_path, out_dir):
    df = pd.read_csv(input_path)

    decisions = extract_patterns(df)

    pattern_summary = make_pattern_summary(decisions)
    critical_coverage = make_critical_coverage(decisions)

    pattern_vector = {
        s: float(pattern_summary.loc[pattern_summary["pattern"] == s, "activation_rate"].iloc[0])
        for s in PATTERN_KEYS
    }

    patterns_json = make_patterns_json(
        label=label,
        decisions=decisions,
        pattern_summary=pattern_summary,
        critical_coverage=critical_coverage,
    )

    decisions.to_csv(
        out_dir / "structure_patterns.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pattern_summary.to_csv(
        out_dir / "pattern_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    critical_coverage.to_csv(
        out_dir / "critical_coverage_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    write_json(
        out_dir / f"pattern_vector_{label}.json",
        pattern_vector,
    )

    write_json(
        out_dir / "patterns.json",
        patterns_json,
    )

    write_alarm_report(
        label=label,
        out_dir=out_dir,
        input_path=input_path,
        decisions=decisions,
        pattern_summary=pattern_summary,
        critical_coverage=critical_coverage,
    )

    return {
        "label": label,
        "n_decisions": len(decisions),
        "n_instances": decisions["instance_id"].nunique() if len(decisions) else 0,
        "EC": float(critical_coverage.iloc[0]["EC"]),
        "CDC": float(critical_coverage.iloc[0]["CDC"]),
        "CDC_STAT": float(critical_coverage.iloc[0]["CDC_STAT"]),
        **pattern_vector,
    }


# ============================================================
# 5. MAIN
# ============================================================

def main():
    print("Running direct KBR vector extraction...")

    summary_rows = []

    for label in ["mild", "strong"]:
        input_path = INPUTS[label]
        out_dir = OUT_DIRS[label]

        if not input_path.exists():
            raise FileNotFoundError(f"Missing input for {label}: {input_path}")

        print(f"\nExtracting {label.upper()}")
        print(f"Input : {input_path}")
        print(f"Output: {out_dir}")

        row = write_outputs(
            label=label,
            input_path=input_path,
            out_dir=out_dir,
        )

        summary_rows.append(row)

        print(row)

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        ROOT / "outputs" / "kbr_inputs" / "kbr_direct_extraction_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nSaved direct extraction summary:")
    print(ROOT / "outputs" / "kbr_inputs" / "kbr_direct_extraction_summary.csv")

    print("\nNow run:")
    print(
        "python src/"
        "10_kbr_test.py"
    )

    print("\nDone.")


if __name__ == "__main__":
    main()