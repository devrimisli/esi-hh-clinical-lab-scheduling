# -*- coding: utf-8 -*-
"""
07b_run_adaptive_q_rule_selector.py

ESI-HH / ESWA Adaptive-Q Rule Selector baseline.

Purpose:
Add a simple learning-based rule selector baseline for the ESWA manuscript.

This script follows the existing project structure used by:
    02_generate_instances3.py
    07_run_baselines.py
    08_compare_esi_hh_vs_baselines_v2.py

It DOES NOT read baseline_solution_jobs.csv.
It reads the same JSON instances as 07_run_baselines.py:
    outputs/instances/exact_train/*.json
    outputs/instances/exact_test/*.json
    outputs/instances/large_test/*.json

Policy:
    Adaptive-Q

Candidate actions:
    FIFO, EDD, SPT, WSPT, SLACK, WMDD, ATC, PRIORITY

State features:
    queue size bin
    STAT share bin
    mean slack bin
    minimum STAT slack bin
    available machine count bin
    regime label

Reward:
    - weighted tardiness increment
    - STAT lateness penalty

Training:
    default: exact_train instances only

Evaluation:
    same 290 instances used by baselines and ESI-HH

Outputs:
outputs/adaptive_q/
    adaptive_q_solution_jobs.csv
    adaptive_q_solution_summary.csv
    adaptive_q_train_log.csv
    adaptive_q_qtable.csv
    adaptive_q_alarm_report.txt

Also creates optional augmented baseline files:
outputs/baselines/
    baseline_solution_summary_plus_adaptive_q.csv
    baseline_solution_jobs_plus_adaptive_q.csv

Use these augmented files only if you want 08_compare... to include Adaptive-Q
without changing the original baseline outputs.
"""

from pathlib import Path
import json
import time
import random
from typing import Dict, List, Any, Tuple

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

OUT_DIR = ROOT / "outputs" / "adaptive_q"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_JOBS = OUT_DIR / "adaptive_q_solution_jobs.csv"
OUT_SUMMARY = OUT_DIR / "adaptive_q_solution_summary.csv"
OUT_TRAIN_LOG = OUT_DIR / "adaptive_q_train_log.csv"
OUT_QTABLE = OUT_DIR / "adaptive_q_qtable.csv"
OUT_ALARM = OUT_DIR / "adaptive_q_alarm_report.txt"

BASELINE_JOBS = ROOT / "outputs" / "baselines" / "baseline_solution_jobs.csv"
BASELINE_SUMMARY = ROOT / "outputs" / "baselines" / "baseline_solution_summary.csv"

OUT_BASELINE_JOBS_PLUS = ROOT / "outputs" / "baselines" / "baseline_solution_jobs_plus_adaptive_q.csv"
OUT_BASELINE_SUMMARY_PLUS = ROOT / "outputs" / "baselines" / "baseline_solution_summary_plus_adaptive_q.csv"


# ============================================================
# 1. CONFIG
# ============================================================

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

OVERWRITE_OUTPUTS = True

POLICY_NAME = "Adaptive-Q"
DISPATCHER_TYPE = "adaptive_q_rule_selector"

RULES = [
    "FIFO",
    "EDD",
    "SPT",
    "WSPT",
    "SLACK",
    "WMDD",
    "ATC",
    "PRIORITY",
]

ATC_K = 2.0
EPS = 1e-9

# Q-learning
EPISODES = 80
ALPHA = 0.20
GAMMA = 0.90
EPSILON_START = 0.30
EPSILON_END = 0.03

# Reward scaling
STAT_LATE_PENALTY = 5000.0

# default is safer for paper: train on exact_train, evaluate on all 290
TRAIN_SPLITS = {"exact_train"}

# If True, create baseline_solution_*_plus_adaptive_q.csv files.
WRITE_AUGMENTED_BASELINE_FILES = True


# ============================================================
# 2. BASIC HELPERS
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
        files.extend(split_files)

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


def released_queue(unscheduled: Dict[int, Dict[str, Any]], t: float) -> List[Dict[str, Any]]:
    return [
        job for job in unscheduled.values()
        if float(job["release_time"]) <= t + EPS
    ]


def next_release_time(unscheduled: Dict[int, Dict[str, Any]]) -> float:
    if not unscheduled:
        return np.inf

    return min(float(job["release_time"]) for job in unscheduled.values())


def slack(job: Dict[str, Any], t: float) -> float:
    return float(job["due_date"] - t - job["processing_time"])


# ============================================================
# 3. RULE SCORES
# ============================================================

def rule_score(
    job: Dict[str, Any],
    queue: List[Dict[str, Any]],
    t: float,
    rule: str,
    pbar: float,
) -> Tuple:
    """
    Return sort key where larger is better.
    Same scoring logic as 07_run_baselines.py.
    """

    r = float(job["release_time"])
    p = float(job["processing_time"])
    d = float(job["due_date"])
    w = float(job["priority_weight"])
    s = slack(job, t)

    if rule == "FIFO":
        return (-r, w, -d, -p, -int(job["job_index"]))

    if rule == "EDD":
        return (-d, w, -r, -p, -int(job["job_index"]))

    if rule == "SPT":
        return (-p, w, -d, -r, -int(job["job_index"]))

    if rule == "PRIORITY":
        return (w, -d, -r, -p, -int(job["job_index"]))

    if rule == "WSPT":
        return (w / max(p, EPS), w, -d, -r, -int(job["job_index"]))

    if rule == "SLACK":
        return (-s, w, -d, -r, -int(job["job_index"]))

    if rule == "WMDD":
        modified_due_component = max(p, d - t)
        return (
            w / max(modified_due_component, EPS),
            w,
            -d,
            -r,
            -p,
            -int(job["job_index"]),
        )

    if rule == "ATC":
        urgency = np.exp(
            -max(d - p - t, 0.0) / max(ATC_K * pbar, EPS)
        )
        atc_score = (w / max(p, EPS)) * urgency

        return (
            atc_score,
            w,
            -d,
            -r,
            -p,
            -int(job["job_index"]),
        )

    raise ValueError(f"Unknown rule: {rule}")


def select_job_by_rule(
    queue: List[Dict[str, Any]],
    machines: List[str],
    selected_machine: str,
    t: float,
    rule: str,
    pbar: float,
) -> Dict[str, Any]:

    feasible = [
        j for j in queue
        if selected_machine in compatible_machine_list(j, machines)
    ]

    if not feasible:
        feasible = queue

    scored = []

    for job in feasible:
        key = rule_score(
            job=job,
            queue=queue,
            t=t,
            rule=rule,
            pbar=pbar,
        )
        scored.append((key, job))

    scored = sorted(scored, key=lambda x: x[0], reverse=True)

    return scored[0][1]


# ============================================================
# 4. Q-STATE
# ============================================================

def bin_queue_size(qsize: int) -> str:
    if qsize <= 1:
        return "Q1"
    if qsize <= 3:
        return "Q2_3"
    if qsize <= 7:
        return "Q4_7"
    if qsize <= 15:
        return "Q8_15"
    return "Q16P"


def bin_stat_share(x: float) -> str:
    if x <= 0:
        return "STAT0"
    if x <= 0.10:
        return "STAT_LOW"
    if x <= 0.25:
        return "STAT_MED"
    return "STAT_HIGH"


def bin_slack(x: float, pbar: float) -> str:
    if not np.isfinite(x):
        return "NA"
    if x <= 0:
        return "LATE_RISK"
    if x <= pbar:
        return "LOW"
    if x <= 3.0 * pbar:
        return "MID"
    return "HIGH"


def bin_avail_machines(n: int) -> str:
    if n <= 1:
        return "M1"
    if n == 2:
        return "M2"
    return "M3P"


def state_key(
    queue: List[Dict[str, Any]],
    free_machines: List[str],
    t: float,
    pbar: float,
    regime: str,
) -> Tuple:
    qsize = len(queue)

    stat_jobs = [
        j for j in queue
        if str(j["priority_class"]) == "STAT"
    ]

    stat_share = len(stat_jobs) / max(1, qsize)

    slacks = [slack(j, t) for j in queue]
    mean_slack = float(np.mean(slacks)) if slacks else np.nan

    stat_slacks = [slack(j, t) for j in stat_jobs]
    min_stat_slack = float(np.min(stat_slacks)) if stat_slacks else np.inf

    return (
        str(regime),
        bin_queue_size(qsize),
        bin_stat_share(stat_share),
        bin_slack(mean_slack, pbar),
        bin_slack(min_stat_slack, pbar) if stat_jobs else "NO_STAT",
        bin_avail_machines(len(free_machines)),
    )


def init_state(qtable: Dict[Tuple, Dict[str, float]], s: Tuple) -> None:
    if s not in qtable:
        qtable[s] = {a: 0.0 for a in RULES}


def choose_action(qtable, s, epsilon: float) -> str:
    init_state(qtable, s)

    if random.random() < epsilon:
        return random.choice(RULES)

    qvals = qtable[s]
    max_q = max(qvals.values())
    best = [a for a, v in qvals.items() if v == max_q]
    return sorted(best)[0]


def greedy_action(qtable, s) -> str:
    init_state(qtable, s)
    qvals = qtable[s]
    max_q = max(qvals.values())
    best = [a for a, v in qvals.items() if v == max_q]
    return sorted(best)[0]


# ============================================================
# 5. METRICS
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
        "machine_load_json": json.dumps(machine_load, ensure_ascii=False),
        "machine_jobs_json": json.dumps(machine_jobs, ensure_ascii=False),
        "machine_load_gap": float(load_gap),
        "machine_load_cv": float(load_cv),
    }


def summarize_solution(
    instance: Dict[str, Any],
    scheduled_rows: List[Dict[str, Any]],
    solve_time_sec: float,
) -> Dict[str, Any]:

    df = pd.DataFrame(scheduled_rows)
    machines = list(instance["machines"])

    if len(df) == 0:
        return {
            "instance_id": instance["instance_id"],
            "split": instance["split"],
            "scenario": instance.get("scenario"),
            "regime": instance.get("regime", instance.get("scenario")),
            "capacity_regime": instance.get("capacity_regime"),
            "n_jobs": 0,
            "n_machines": len(machines),
            "policy": POLICY_NAME,
            "dispatcher_type": DISPATCHER_TYPE,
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

    avg_decision_time_ms = 1000.0 * solve_time_sec / max(1, n_jobs)

    summary = {
        "instance_id": instance["instance_id"],
        "split": instance["split"],
        "scenario": instance.get("scenario"),
        "regime": instance.get("regime", instance.get("scenario")),
        "capacity_regime": instance.get("capacity_regime"),
        "n_jobs": n_jobs,
        "n_machines": len(machines),

        "policy": POLICY_NAME,
        "dispatcher_type": DISPATCHER_TYPE,
        "variant_role": "learning_baseline",

        "total_weighted_tardiness": total_weighted_tardiness,
        "total_tardiness": total_tardiness,
        "mean_tardiness": mean_tardiness,
        "max_tardiness": max_tardiness,
        "late_rate": late_rate,
        "mean_flow_time": mean_flow_time,

        "solve_time_sec": float(solve_time_sec),
        "avg_decision_time_ms": float(avg_decision_time_ms),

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
# 6. DISPATCH SIMULATION WITH Q-SELECTED RULE
# ============================================================

def dispatch_instance_adaptive_q(
    instance: Dict[str, Any],
    qtable: Dict[Tuple, Dict[str, float]],
    train: bool,
    epsilon: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:

    start_clock = time.perf_counter()

    instance_id = instance["instance_id"]
    split = instance["split"]
    scenario = instance.get("scenario")
    regime = instance.get("regime", scenario)
    capacity_regime = instance.get("capacity_regime")
    machines = list(instance["machines"])
    n_machines = len(machines)

    job_rows = [job_to_row(j) for j in instance["jobs"]]
    pbar = float(np.mean([j["processing_time"] for j in job_rows]))

    unscheduled = {
        int(j["job_index"]): j
        for j in job_rows
    }

    machine_available = {
        m: 0.0
        for m in machines
    }

    scheduled_rows = []
    decision_counter = 0
    decision_logs = []

    last_state = None
    last_action = None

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

            s = state_key(
                queue=queue,
                free_machines=free_machines,
                t=t,
                pbar=pbar,
                regime=regime,
            )

            if train:
                action = choose_action(qtable, s, epsilon)
            else:
                action = greedy_action(qtable, s)

            selected_job = select_job_by_rule(
                queue=queue,
                machines=machines,
                selected_machine=m,
                t=t,
                rule=action,
                pbar=pbar,
            )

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
            weighted_tardiness = w_j * tardiness

            is_stat_late = (
                str(selected_job["priority_class"]) == "STAT"
                and tardiness > 0
            )

            reward = -weighted_tardiness
            if is_stat_late:
                reward -= STAT_LATE_PENALTY

            row = {
                "instance_id": instance_id,
                "split": split,
                "scenario": scenario,
                "regime": regime,
                "capacity_regime": capacity_regime,
                "n_machines": n_machines,

                "policy": POLICY_NAME,
                "dispatcher_type": DISPATCHER_TYPE,
                "selected_rule": action,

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
                "weighted_tardiness": weighted_tardiness,
                "lateness": lateness,
                "flow_time": flow_time,
                "is_late": int(tardiness > 0),

                "slack_at_dispatch": d_j - start_time - p_j,

                "compatible_machines": " | ".join(
                    compatible_machine_list(selected_job, machines)
                ),
                "observed_device": selected_job.get("observed_device", ""),
                "row_count": selected_job.get("row_count", np.nan),
                "n_tests": selected_job.get("n_tests", np.nan),
            }

            scheduled_rows.append(row)

            machine_available[m] = completion_time
            del unscheduled[j_idx]

            next_queue = released_queue(unscheduled, min(machine_available.values()))

            if next_queue:
                next_free = [
                    mm for mm in machines
                    if machine_available[mm] <= min(machine_available.values()) + EPS
                ]
                s_next = state_key(
                    queue=next_queue,
                    free_machines=next_free,
                    t=min(machine_available.values()),
                    pbar=pbar,
                    regime=regime,
                )
            else:
                s_next = None

            if train:
                init_state(qtable, s)
                old_q = qtable[s][action]

                if s_next is None:
                    target = reward
                else:
                    init_state(qtable, s_next)
                    target = reward + GAMMA * max(qtable[s_next].values())

                qtable[s][action] = old_q + ALPHA * (target - old_q)

            decision_logs.append({
                "instance_id": instance_id,
                "split": split,
                "scenario": scenario,
                "regime": regime,
                "decision_index": decision_counter,
                "state": "|".join(map(str, s)),
                "action_rule": action,
                "reward": reward,
                "weighted_tardiness_increment": weighted_tardiness,
                "is_STAT_late": int(is_stat_late),
                "epsilon": epsilon if train else 0.0,
                "train": int(train),
            })

            decision_counter += 1

    solve_time = time.perf_counter() - start_clock

    summary = summarize_solution(
        instance=instance,
        scheduled_rows=scheduled_rows,
        solve_time_sec=solve_time,
    )

    return scheduled_rows, summary, decision_logs


# ============================================================
# 7. TRAINING AND EVALUATION
# ============================================================

def epsilon_for_episode(ep: int) -> float:
    if EPISODES <= 1:
        return EPSILON_END

    frac = (ep - 1) / max(1, EPISODES - 1)
    return EPSILON_START + frac * (EPSILON_END - EPSILON_START)


def train_qtable(train_files: List[Path]) -> Tuple[Dict[Tuple, Dict[str, float]], pd.DataFrame]:
    qtable = {}
    train_rows = []

    print(f"\nTraining Adaptive-Q on {len(train_files)} files")
    print(f"Episodes: {EPISODES}")

    for ep in range(1, EPISODES + 1):
        eps = epsilon_for_episode(ep)
        files = train_files.copy()
        random.shuffle(files)

        ep_wt = 0.0
        ep_stat_late = []

        for path in files:
            instance = read_json(path)

            _, summary, _ = dispatch_instance_adaptive_q(
                instance=instance,
                qtable=qtable,
                train=True,
                epsilon=eps,
            )

            ep_wt += summary["total_weighted_tardiness"]
            ep_stat_late.append(summary.get("STAT_late_rate", np.nan))

        train_rows.append({
            "episode": ep,
            "epsilon": eps,
            "total_train_wt": ep_wt,
            "mean_train_STAT_late_rate": float(np.nanmean(ep_stat_late)),
            "n_states": len(qtable),
        })

        print(
            f"episode={ep:03d} "
            f"eps={eps:.3f} "
            f"train_WT={ep_wt:.2f} "
            f"STAT_late={np.nanmean(ep_stat_late):.4f} "
            f"states={len(qtable)}"
        )

    return qtable, pd.DataFrame(train_rows)


def qtable_to_dataframe(qtable: Dict[Tuple, Dict[str, float]]) -> pd.DataFrame:
    rows = []

    for state, actions in qtable.items():
        row = {
            "state": "|".join(map(str, state)),
            "regime": state[0],
            "queue_size_bin": state[1],
            "stat_share_bin": state[2],
            "mean_slack_bin": state[3],
            "min_STAT_slack_bin": state[4],
            "available_machine_bin": state[5],
        }

        for a in RULES:
            row[f"Q_{a}"] = actions.get(a, 0.0)

        best_q = max(actions.values())
        best_actions = [a for a, v in actions.items() if v == best_q]
        row["best_rule"] = sorted(best_actions)[0]
        row["best_Q"] = best_q

        rows.append(row)

    return pd.DataFrame(rows)


def evaluate_policy(instance_files: List[Path], qtable: Dict[Tuple, Dict[str, float]]):
    all_job_rows = []
    all_summary_rows = []
    all_decision_logs = []

    print(f"\nEvaluating Adaptive-Q on {len(instance_files)} files")

    for i, path in enumerate(instance_files, start=1):
        instance = read_json(path)

        scheduled_rows, summary, decision_logs = dispatch_instance_adaptive_q(
            instance=instance,
            qtable=qtable,
            train=False,
            epsilon=0.0,
        )

        all_job_rows.extend(scheduled_rows)
        all_summary_rows.append(summary)
        all_decision_logs.extend(decision_logs)

        print(
            f"[{i}/{len(instance_files)}] {path.name} "
            f"WT={summary['total_weighted_tardiness']:.2f} "
            f"late={summary['late_rate']:.3f} "
            f"STAT_late={summary['STAT_late_rate']:.3f} "
            f"time={summary['solve_time_sec']:.4f}s"
        )

    return (
        pd.DataFrame(all_job_rows),
        pd.DataFrame(all_summary_rows),
        pd.DataFrame(all_decision_logs),
    )


# ============================================================
# 8. AUGMENTED BASELINE FILES
# ============================================================

def write_augmented_baseline_files(adaptive_jobs: pd.DataFrame, adaptive_summary: pd.DataFrame):
    if not WRITE_AUGMENTED_BASELINE_FILES:
        return

    if BASELINE_SUMMARY.exists():
        base_summary = pd.read_csv(BASELINE_SUMMARY)
        base_summary_plus = pd.concat(
            [base_summary, adaptive_summary],
            ignore_index=True,
            sort=False,
        )
        base_summary_plus.to_csv(
            OUT_BASELINE_SUMMARY_PLUS,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"Saved augmented baseline summary: {OUT_BASELINE_SUMMARY_PLUS}")
    else:
        print(f"WARNING: baseline summary not found, skipped: {BASELINE_SUMMARY}")

    if BASELINE_JOBS.exists():
        base_jobs = pd.read_csv(BASELINE_JOBS)
        base_jobs_plus = pd.concat(
            [base_jobs, adaptive_jobs],
            ignore_index=True,
            sort=False,
        )
        base_jobs_plus.to_csv(
            OUT_BASELINE_JOBS_PLUS,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"Saved augmented baseline jobs: {OUT_BASELINE_JOBS_PLUS}")
    else:
        print(f"WARNING: baseline jobs not found, skipped: {BASELINE_JOBS}")


# ============================================================
# 9. REPORT
# ============================================================

def write_alarm_report(summary_df: pd.DataFrame, train_log: pd.DataFrame, qtable_df: pd.DataFrame):
    lines = []

    lines.append("Adaptive-Q Rule Selector Report")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Policy: {POLICY_NAME}")
    lines.append(f"Candidate rules: {', '.join(RULES)}")
    lines.append(f"Training splits: {', '.join(sorted(TRAIN_SPLITS))}")
    lines.append(f"Episodes: {EPISODES}")
    lines.append(f"Alpha: {ALPHA}")
    lines.append(f"Gamma: {GAMMA}")
    lines.append(f"Epsilon start/end: {EPSILON_START} -> {EPSILON_END}")
    lines.append(f"STAT late penalty: {STAT_LATE_PENALTY}")
    lines.append("")
    lines.append("Overall evaluation")
    lines.append("-" * 70)

    overall = (
        summary_df
        .groupby("policy")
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
        )
        .reset_index()
    )

    lines.append(overall.to_string(index=False))
    lines.append("")
    lines.append("By scenario")
    lines.append("-" * 70)

    scenario = (
        summary_df
        .groupby(["scenario", "capacity_regime", "n_machines", "policy"])
        .agg(
            n_instances=("instance_id", "count"),
            mean_wt=("total_weighted_tardiness", "mean"),
            mean_late_rate=("late_rate", "mean"),
            mean_STAT_late_rate=("STAT_late_rate", "mean"),
            mean_decision_ms=("avg_decision_time_ms", "mean"),
        )
        .reset_index()
        .sort_values(["scenario"])
    )

    lines.append(scenario.to_string(index=False))
    lines.append("")
    lines.append("Q-table")
    lines.append("-" * 70)
    lines.append(f"Number of learned states: {len(qtable_df)}")

    if len(train_log) > 0:
        lines.append("")
        lines.append("Last training episodes")
        lines.append("-" * 70)
        lines.append(train_log.tail(10).to_string(index=False))

    with open(OUT_ALARM, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# 10. MAIN
# ============================================================

def main():
    if OVERWRITE_OUTPUTS:
        for p in [
            OUT_JOBS,
            OUT_SUMMARY,
            OUT_TRAIN_LOG,
            OUT_QTABLE,
            OUT_ALARM,
            OUT_BASELINE_JOBS_PLUS,
            OUT_BASELINE_SUMMARY_PLUS,
        ]:
            if p.exists():
                p.unlink()

    all_files = collect_instance_files()

    if len(all_files) == 0:
        raise FileNotFoundError(
            "No instance JSON files found under outputs/instances. "
            "Run 02_generate_instances3.py first."
        )

    train_files = [
        p for p in all_files
        if p.parent.name in TRAIN_SPLITS
    ]

    if len(train_files) == 0:
        raise FileNotFoundError(
            "No training files found for Adaptive-Q. "
            "Expected exact_train instances."
        )

    print("\nAdaptive-Q Rule Selector")
    print("=" * 70)
    print(f"ROOT: {ROOT}")
    print(f"Train files: {len(train_files)}")
    print(f"Evaluation files: {len(all_files)}")
    print(f"Candidate rules: {RULES}")

    qtable, train_log = train_qtable(train_files)

    qtable_df = qtable_to_dataframe(qtable)

    jobs_df, summary_df, decision_log_df = evaluate_policy(all_files, qtable)

    jobs_df.to_csv(OUT_JOBS, index=False, encoding="utf-8-sig")
    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    train_log.to_csv(OUT_TRAIN_LOG, index=False, encoding="utf-8-sig")
    qtable_df.to_csv(OUT_QTABLE, index=False, encoding="utf-8-sig")

    write_augmented_baseline_files(jobs_df, summary_df)
    write_alarm_report(summary_df, train_log, qtable_df)

    print("\nSaved:")
    print(OUT_JOBS)
    print(OUT_SUMMARY)
    print(OUT_TRAIN_LOG)
    print(OUT_QTABLE)
    print(OUT_ALARM)

    print("\nOverall:")
    print(
        summary_df
        .groupby("policy")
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
        )
        .reset_index()
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
