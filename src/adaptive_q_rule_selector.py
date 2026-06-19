#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adaptive-Q Rule Selector baseline for priority-weighted laboratory scheduling.

Purpose
-------
This script trains and evaluates a lightweight tabular Q-learning rule selector.
The agent does not choose jobs directly. Instead, at each dispatching epoch it
selects one rule from a fixed rule portfolio:
FIFO, EDD, SPT, PRIORITY, WSPT, SLACK, WMDD, ATC.

The selected rule then dispatches one feasible job-analyser pair.

Expected input
--------------
CSV file with at least the following columns:

Required:
    instance_id
    job_id
    release_time
    processing_time
    due_date
    weight
    priority

Optional:
    eligible_machines   # e.g., "M1|M2" or "M1,M2"; if absent, all machines are eligible
    machine_count       # instance-level number of analysers; if absent, --machine-count is used
    regime              # optional, used only for grouped reporting

Column aliases accepted:
    processing_time: p, service_time, service_time_proxy, processing_time_proxy
    due_date: d, due
    release_time: r, release
    weight: w, priority_weight
    priority: priority_class

Example
-------
python adaptive_q_rule_selector.py \
    --train exact_train_jobs.csv \
    --test large_test_jobs.csv \
    --out adaptive_q_outputs \
    --episodes 300 \
    --machine-count 3

Outputs
-------
adaptive_q_summary.csv       aggregate test metrics
adaptive_q_by_regime.csv     regime-level metrics if regime column exists
adaptive_q_qtable.csv        learned Q-table
adaptive_q_policy.csv        greedy state-to-rule policy
adaptive_q_report.txt        manuscript-ready result summary
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


RULES = ["FIFO", "EDD", "SPT", "PRIORITY", "WSPT", "SLACK", "WMDD", "ATC"]


def _first_existing(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    return None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize likely column aliases to the names used by this script."""
    aliases = {
        "instance_id": ["instance_id", "instance", "inst", "case_id"],
        "job_id": ["job_id", "job", "sample_id", "id"],
        "release_time": ["release_time", "release", "r", "r_j"],
        "processing_time": [
            "processing_time", "service_time", "service_time_proxy",
            "processing_time_proxy", "p", "p_j"
        ],
        "due_date": ["due_date", "due", "d", "d_j"],
        "weight": ["weight", "priority_weight", "w", "w_j"],
        "priority": ["priority", "priority_class", "class"],
        "eligible_machines": ["eligible_machines", "eligible", "M_j", "machines_eligible"],
        "machine_count": ["machine_count", "machines", "num_machines", "capacity"],
        "regime": ["regime", "scenario", "stress_regime"],
    }

    rename = {}
    for target, cands in aliases.items():
        col = _first_existing(df, cands)
        if col is not None:
            rename[col] = target
    df = df.rename(columns=rename).copy()

    required = ["instance_id", "job_id", "release_time", "processing_time", "due_date", "weight", "priority"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns after alias normalization: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    for c in ["release_time", "processing_time", "due_date", "weight"]:
        df[c] = pd.to_numeric(df[c], errors="raise")

    df["priority"] = df["priority"].astype(str).str.upper().str.strip()
    return df


def parse_eligible(value, default_machines: List[str]) -> List[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default_machines
    if isinstance(value, list):
        return [str(x).strip() for x in value]
    text = str(value).strip()
    if not text:
        return default_machines
    # Try Python/JSON list forms first.
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(x).strip() for x in parsed]
    except Exception:
        pass
    # Fallback delimiters.
    for sep in ["|", ",", ";", "/"]:
        if sep in text:
            return [x.strip() for x in text.split(sep) if x.strip()]
    return [text]


def infer_machines(inst_df: pd.DataFrame, fallback_machine_count: int) -> List[str]:
    if "machine_count" in inst_df.columns and not inst_df["machine_count"].isna().all():
        k = int(inst_df["machine_count"].dropna().iloc[0])
        return [f"M{i+1}" for i in range(k)]
    if "eligible_machines" in inst_df.columns:
        machines = set()
        for v in inst_df["eligible_machines"]:
            for m in parse_eligible(v, []):
                machines.add(m)
        if machines:
            return sorted(machines)
    return [f"M{i+1}" for i in range(fallback_machine_count)]


def priority_rank(priority: str, weight: float) -> float:
    p = str(priority).upper()
    if "STAT" in p or "URG" in p:
        return 3.0
    if "INPAT" in p or "IN" == p or "ADMIT" in p:
        return 2.0
    if "ROUT" in p:
        return 1.0
    # Fallback: use weight if labels are non-standard.
    return float(weight)


def is_stat(priority: str) -> bool:
    p = str(priority).upper()
    return ("STAT" in p) or ("URG" in p)


@dataclass
class DispatchResult:
    schedule: pd.DataFrame
    metrics: Dict[str, float]


class StateDiscretizer:
    """
    Simple operational state discretizer for tabular Q-learning.

    The bins are deliberately coarse to keep the baseline lightweight and stable.
    """

    def __init__(self):
        self.queue_bins = (5, 20)
        self.stat_share_bins = (0.0, 0.25)
        self.slack_bins = (-1.0, 0.0, 30.0)
        self.machine_bins = (1, 2)
        self.pressure_bins = (2.0, 8.0)

    def state(self, ready: pd.DataFrame, available_count: int, t: float) -> Tuple[str, str, str, str, str]:
        qn = len(ready)
        if qn <= self.queue_bins[0]:
            q_bin = "Q_LOW"
        elif qn <= self.queue_bins[1]:
            q_bin = "Q_MED"
        else:
            q_bin = "Q_HIGH"

        if qn == 0:
            stat_share = 0.0
        else:
            stat_share = float(ready["priority"].map(is_stat).mean())
        if stat_share == 0:
            stat_bin = "STAT_NONE"
        elif stat_share <= self.stat_share_bins[1]:
            stat_bin = "STAT_MED"
        else:
            stat_bin = "STAT_HIGH"

        stat_ready = ready[ready["priority"].map(is_stat)]
        if stat_ready.empty:
            slack_bin = "STATSLACK_NONE"
        else:
            min_stat_slack = float((stat_ready["due_date"] - t - stat_ready["processing_time"]).min())
            if min_stat_slack < self.slack_bins[0]:
                slack_bin = "STATSLACK_NEG"
            elif min_stat_slack < self.slack_bins[2]:
                slack_bin = "STATSLACK_LOW"
            else:
                slack_bin = "STATSLACK_OK"

        if available_count <= self.machine_bins[0]:
            mach_bin = "M_LOW"
        elif available_count <= self.machine_bins[1]:
            mach_bin = "M_MED"
        else:
            mach_bin = "M_HIGH"

        pressure = qn / max(available_count, 1)
        if pressure <= self.pressure_bins[0]:
            pressure_bin = "P_LOW"
        elif pressure <= self.pressure_bins[1]:
            pressure_bin = "P_MED"
        else:
            pressure_bin = "P_HIGH"

        return (q_bin, stat_bin, slack_bin, mach_bin, pressure_bin)


def choose_machine(row: pd.Series, available_machines: List[str], machine_load: Dict[str, float]) -> str:
    elig = row["eligible_list"]
    feasible = [m for m in available_machines if m in elig]
    if not feasible:
        raise RuntimeError("No feasible machine for selected job.")
    # Prefer lower accumulated load for mild congestion awareness.
    return sorted(feasible, key=lambda m: (machine_load.get(m, 0.0), m))[0]


def rule_select_job(
    rule: str,
    ready: pd.DataFrame,
    available_machines: List[str],
    machine_load: Dict[str, float],
    t: float,
) -> Tuple[int, str]:
    """Return selected row index and selected machine."""
    feasible = ready[ready["eligible_list"].apply(lambda xs: any(m in xs for m in available_machines))].copy()
    if feasible.empty:
        raise RuntimeError("No feasible ready jobs although ready queue is non-empty.")

    feasible["slack"] = feasible["due_date"] - t - feasible["processing_time"]
    feasible["rank"] = feasible.apply(lambda r: priority_rank(r["priority"], r["weight"]), axis=1)
    pbar = max(float(feasible["processing_time"].mean()), 1e-9)

    if rule == "FIFO":
        feasible["_score"] = feasible["release_time"]
        selected_idx = feasible.sort_values(["_score", "due_date", "job_id"], ascending=[True, True, True]).index[0]
    elif rule == "EDD":
        feasible["_score"] = feasible["due_date"]
        selected_idx = feasible.sort_values(["_score", "release_time", "job_id"], ascending=[True, True, True]).index[0]
    elif rule == "SPT":
        feasible["_score"] = feasible["processing_time"]
        selected_idx = feasible.sort_values(["_score", "due_date", "job_id"], ascending=[True, True, True]).index[0]
    elif rule == "PRIORITY":
        selected_idx = feasible.sort_values(
            ["rank", "slack", "due_date", "job_id"],
            ascending=[False, True, True, True]
        ).index[0]
    elif rule == "WSPT":
        feasible["_score"] = feasible["processing_time"] / feasible["weight"].clip(lower=1e-9)
        selected_idx = feasible.sort_values(["_score", "due_date", "job_id"], ascending=[True, True, True]).index[0]
    elif rule == "SLACK":
        selected_idx = feasible.sort_values(["slack", "rank", "due_date", "job_id"], ascending=[True, False, True, True]).index[0]
    elif rule == "WMDD":
        # Weighted modified due date proxy: prioritize lower modified due date per weight.
        feasible["_score"] = np.maximum(feasible["due_date"], t + feasible["processing_time"]) / feasible["weight"].clip(lower=1e-9)
        selected_idx = feasible.sort_values(["_score", "slack", "job_id"], ascending=[True, True, True]).index[0]
    elif rule == "ATC":
        k = 2.0
        slack_pos = np.maximum(feasible["due_date"] - t - feasible["processing_time"], 0.0)
        feasible["_score"] = (feasible["weight"] / feasible["processing_time"].clip(lower=1e-9)) * np.exp(
            -slack_pos / (k * pbar)
        )
        selected_idx = feasible.sort_values(["_score", "rank", "due_date", "job_id"], ascending=[False, False, True, True]).index[0]
    else:
        raise ValueError(f"Unknown rule: {rule}")

    selected = feasible.loc[selected_idx]
    machine = choose_machine(selected, available_machines, machine_load)
    return int(selected_idx), machine


class AdaptiveQSelector:
    def __init__(
        self,
        alpha: float = 0.20,
        gamma: float = 0.90,
        epsilon_start: float = 0.25,
        epsilon_end: float = 0.02,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.rng = random.Random(seed)
        self.q = defaultdict(lambda: {a: 0.0 for a in RULES})
        self.discretizer = StateDiscretizer()

    def epsilon(self, episode: int, episodes: int) -> float:
        if episodes <= 1:
            return self.epsilon_end
        frac = episode / (episodes - 1)
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def select_action(self, state, epsilon: float) -> str:
        if self.rng.random() < epsilon:
            return self.rng.choice(RULES)
        qs = self.q[state]
        max_q = max(qs.values())
        best = [a for a, v in qs.items() if abs(v - max_q) < 1e-12]
        return sorted(best)[0]

    def update(self, state, action: str, reward: float, next_state) -> None:
        current = self.q[state][action]
        target = reward + self.gamma * max(self.q[next_state].values())
        self.q[state][action] = current + self.alpha * (target - current)


def calculate_reward(
    selected_row: pd.Series,
    completion: float,
    t: float,
    ready_before: pd.DataFrame,
    selected_priority: str,
    reward_scale: float,
    stat_penalty: float,
    inversion_penalty: float,
) -> float:
    tardiness = max(0.0, completion - float(selected_row["due_date"]))
    wt_inc = float(selected_row["weight"]) * tardiness
    penalty = wt_inc / max(reward_scale, 1.0)

    if is_stat(selected_priority) and tardiness > 0:
        penalty += stat_penalty

    # Avoidable priority inversion: STAT waiting with limited slack, but selected job is not STAT.
    stat_ready = ready_before[ready_before["priority"].map(is_stat)].copy()
    if (not is_stat(selected_priority)) and (not stat_ready.empty):
        stat_ready["slack"] = stat_ready["due_date"] - t - stat_ready["processing_time"]
        if float(stat_ready["slack"].min()) <= 0:
            penalty += inversion_penalty

    return -penalty


def simulate_instance(
    inst_df: pd.DataFrame,
    selector: Optional[AdaptiveQSelector] = None,
    fixed_rule: Optional[str] = None,
    train: bool = False,
    episode: int = 0,
    episodes: int = 1,
    fallback_machine_count: int = 3,
    reward_scale: float = 1000.0,
    stat_penalty: float = 5.0,
    inversion_penalty: float = 2.0,
) -> DispatchResult:
    df = inst_df.copy().reset_index(drop=True)
    machines = infer_machines(df, fallback_machine_count=fallback_machine_count)
    default_machines = machines[:]
    if "eligible_machines" in df.columns:
        df["eligible_list"] = df["eligible_machines"].apply(lambda v: parse_eligible(v, default_machines))
    else:
        df["eligible_list"] = [default_machines for _ in range(len(df))]

    t = float(df["release_time"].min())
    unscheduled = set(df.index.tolist())
    machine_available = {m: t for m in machines}
    machine_load = {m: 0.0 for m in machines}
    records = []
    decision_times = []

    while unscheduled:
        available_machines = [m for m, av in machine_available.items() if av <= t + 1e-9]
        ready_idx = [
            idx for idx in unscheduled
            if float(df.loc[idx, "release_time"]) <= t + 1e-9
        ]
        ready = df.loc[ready_idx].copy() if ready_idx else pd.DataFrame(columns=df.columns)

        # Keep only jobs that are feasible for at least one currently available machine.
        if ready_idx and available_machines:
            feasible_ready = ready[ready["eligible_list"].apply(lambda xs: any(m in xs for m in available_machines))]
        else:
            feasible_ready = pd.DataFrame(columns=df.columns)

        if feasible_ready.empty:
            next_releases = [float(df.loc[idx, "release_time"]) for idx in unscheduled if float(df.loc[idx, "release_time"]) > t + 1e-9]
            next_machine_times = [av for av in machine_available.values() if av > t + 1e-9]
            candidates = next_releases + next_machine_times
            if not candidates:
                # If all jobs are released but no machine is available due to numerical precision, advance to earliest machine.
                candidates = list(machine_available.values())
            t = min(candidates)
            continue

        start_decision = time.perf_counter()
        if selector is not None:
            state = selector.discretizer.state(feasible_ready, len(available_machines), t)
            eps = selector.epsilon(episode, episodes) if train else 0.0
            action = selector.select_action(state, eps)
        else:
            state = None
            action = fixed_rule or "ATC"

        selected_idx, selected_machine = rule_select_job(action, feasible_ready, available_machines, machine_load, t)
        decision_times.append((time.perf_counter() - start_decision) * 1000.0)

        row = df.loc[selected_idx]
        start = max(t, float(row["release_time"]), machine_available[selected_machine])
        completion = start + float(row["processing_time"])
        tardiness = max(0.0, completion - float(row["due_date"]))
        selected_priority = str(row["priority"])

        # Q update after the dispatch step.
        if selector is not None and train:
            reward = calculate_reward(
                selected_row=row,
                completion=completion,
                t=t,
                ready_before=feasible_ready,
                selected_priority=selected_priority,
                reward_scale=reward_scale,
                stat_penalty=stat_penalty,
                inversion_penalty=inversion_penalty,
            )

        records.append({
            "instance_id": row["instance_id"],
            "regime": row["regime"] if "regime" in df.columns else "ALL",
            "job_id": row["job_id"],
            "selected_rule": action,
            "machine": selected_machine,
            "start": start,
            "completion": completion,
            "release_time": row["release_time"],
            "processing_time": row["processing_time"],
            "due_date": row["due_date"],
            "weight": row["weight"],
            "priority": row["priority"],
            "tardiness": tardiness,
            "weighted_tardiness": float(row["weight"]) * tardiness,
            "flow_time": completion - float(row["release_time"]),
            "late": 1 if tardiness > 0 else 0,
            "stat": 1 if is_stat(row["priority"]) else 0,
        })

        machine_available[selected_machine] = completion
        machine_load[selected_machine] += float(row["processing_time"])
        unscheduled.remove(selected_idx)

        # Advance to next decision time: keep same t if another machine is available and ready jobs remain;
        # otherwise move to next event.
        t = min([av for av in machine_available.values()] + [float(df.loc[idx, "release_time"]) for idx in unscheduled]) if unscheduled else t

        if selector is not None and train:
            # Build next state at new time.
            next_available = [m for m, av in machine_available.items() if av <= t + 1e-9]
            next_ready_idx = [idx for idx in unscheduled if float(df.loc[idx, "release_time"]) <= t + 1e-9]
            next_ready = df.loc[next_ready_idx].copy() if next_ready_idx else pd.DataFrame(columns=df.columns)
            if not next_ready.empty and next_available:
                next_ready = next_ready[next_ready["eligible_list"].apply(lambda xs: any(m in xs for m in next_available))]
            next_state = selector.discretizer.state(next_ready, len(next_available), t) if not next_ready.empty else ("Q_LOW", "STAT_NONE", "STATSLACK_NONE", "M_LOW", "P_LOW")
            selector.update(state, action, reward, next_state)

    schedule = pd.DataFrame(records)
    metrics = compute_metrics(schedule)
    metrics["decision_ms"] = float(np.mean(decision_times)) if decision_times else 0.0
    return DispatchResult(schedule=schedule, metrics=metrics)


def compute_metrics(schedule: pd.DataFrame) -> Dict[str, float]:
    n = len(schedule)
    stat = schedule[schedule["stat"] == 1]
    inpatient = schedule[schedule["priority"].str.contains("INPAT|ADMIT", case=False, regex=True, na=False)]
    routine = schedule[schedule["priority"].str.contains("ROUT", case=False, regex=True, na=False)]

    def late_rate(x: pd.DataFrame) -> float:
        return float(x["late"].mean()) if len(x) else np.nan

    return {
        "jobs": int(n),
        "mean_wt": float(schedule["weighted_tardiness"].sum()),  # instance-level WT
        "late_rate": late_rate(schedule),
        "stat_late": late_rate(stat),
        "inpatient_late": late_rate(inpatient),
        "routine_late": late_rate(routine),
        "mean_flow": float(schedule["flow_time"].mean()) if n else np.nan,
    }


def aggregate_instance_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    df = pd.DataFrame(rows)
    out = {
        "instances": int(len(df)),
        "mean_wt": float(df["mean_wt"].mean()),
        "median_wt": float(df["mean_wt"].median()),
        "late_rate": float(df["late_rate"].mean()),
        "stat_late": float(df["stat_late"].mean()),
        "inpatient_late": float(df["inpatient_late"].mean(skipna=True)),
        "routine_late": float(df["routine_late"].mean(skipna=True)),
        "mean_flow": float(df["mean_flow"].mean()),
        "decision_ms": float(df["decision_ms"].mean()),
    }
    return out


def train_adaptive_q(
    train_df: pd.DataFrame,
    episodes: int,
    seed: int,
    fallback_machine_count: int,
    alpha: float,
    gamma: float,
    epsilon_start: float,
    epsilon_end: float,
    stat_penalty: float,
    inversion_penalty: float,
) -> AdaptiveQSelector:
    selector = AdaptiveQSelector(
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        seed=seed,
    )

    # Reward scale stabilizes Q updates across time units and instance sizes.
    reward_scale = max(float(train_df["weight"].median() * train_df["processing_time"].median()), 1.0)

    instance_ids = list(train_df["instance_id"].unique())
    rng = random.Random(seed)

    for ep in range(episodes):
        rng.shuffle(instance_ids)
        for inst_id in instance_ids:
            inst = train_df[train_df["instance_id"] == inst_id]
            simulate_instance(
                inst,
                selector=selector,
                train=True,
                episode=ep,
                episodes=episodes,
                fallback_machine_count=fallback_machine_count,
                reward_scale=reward_scale,
                stat_penalty=stat_penalty,
                inversion_penalty=inversion_penalty,
            )

    return selector


def evaluate_policy(
    df: pd.DataFrame,
    selector: Optional[AdaptiveQSelector],
    fixed_rule: Optional[str],
    fallback_machine_count: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    schedules = []
    metric_rows = []
    for inst_id, inst in df.groupby("instance_id", sort=False):
        res = simulate_instance(
            inst,
            selector=selector,
            fixed_rule=fixed_rule,
            train=False,
            fallback_machine_count=fallback_machine_count,
        )
        schedules.append(res.schedule)
        row = dict(res.metrics)
        row["instance_id"] = inst_id
        row["regime"] = inst["regime"].iloc[0] if "regime" in inst.columns else "ALL"
        metric_rows.append(row)

    return pd.concat(schedules, ignore_index=True), pd.DataFrame(metric_rows)


def export_q(selector: AdaptiveQSelector, out_dir: Path) -> None:
    rows = []
    policy_rows = []
    for state, qvals in selector.q.items():
        row = {"state": "|".join(state)}
        row.update(qvals)
        rows.append(row)

        best_rule = max(qvals, key=qvals.get)
        policy_rows.append({"state": "|".join(state), "selected_rule": best_rule, "q_value": qvals[best_rule]})

    pd.DataFrame(rows).sort_values("state").to_csv(out_dir / "adaptive_q_qtable.csv", index=False)
    pd.DataFrame(policy_rows).sort_values("state").to_csv(out_dir / "adaptive_q_policy.csv", index=False)


def write_report(summary: Dict[str, float], by_regime: Optional[pd.DataFrame], out_dir: Path) -> None:
    lines = []
    lines.append("Adaptive-Q Rule Selector baseline report")
    lines.append("=" * 48)
    lines.append("")
    lines.append("Aggregate test performance:")
    for k, v in summary.items():
        if isinstance(v, float):
            lines.append(f"- {k}: {v:.6f}")
        else:
            lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("Manuscript-ready sentence:")
    lines.append(
        "Adaptive-Q was evaluated as a lightweight learning-based rule-selection baseline. "
        f"On the test set, it achieved mean weighted tardiness of {summary['mean_wt']:.4f}, "
        f"STAT late rate of {summary['stat_late']:.4f}, overall late rate of {summary['late_rate']:.4f}, "
        f"and average decision time of {summary['decision_ms']:.4f} ms."
    )
    lines.append("")
    if by_regime is not None and not by_regime.empty:
        lines.append("Regime-level performance:")
        for _, r in by_regime.iterrows():
            lines.append(
                f"- {r['regime']}: mean WT={r['mean_wt']:.4f}, "
                f"STAT late={r['stat_late']:.4f}, decision ms={r['decision_ms']:.4f}"
            )
    (out_dir / "adaptive_q_report.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Training CSV path.")
    parser.add_argument("--test", required=True, help="Test CSV path.")
    parser.add_argument("--out", default="adaptive_q_outputs", help="Output directory.")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--machine-count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.20)
    parser.add_argument("--gamma", type=float, default=0.90)
    parser.add_argument("--epsilon-start", type=float, default=0.25)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--stat-penalty", type=float, default=5.0)
    parser.add_argument("--inversion-penalty", type=float, default=2.0)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = normalize_columns(pd.read_csv(args.train))
    test_df = normalize_columns(pd.read_csv(args.test))

    selector = train_adaptive_q(
        train_df=train_df,
        episodes=args.episodes,
        seed=args.seed,
        fallback_machine_count=args.machine_count,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        stat_penalty=args.stat_penalty,
        inversion_penalty=args.inversion_penalty,
    )

    schedule, inst_metrics = evaluate_policy(
        test_df,
        selector=selector,
        fixed_rule=None,
        fallback_machine_count=args.machine_count,
    )

    summary = aggregate_instance_metrics(inst_metrics.to_dict("records"))
    summary_df = pd.DataFrame([summary])
    by_regime = None
    if "regime" in inst_metrics.columns:
        by_regime = inst_metrics.groupby("regime", as_index=False).agg({
            "mean_wt": "mean",
            "late_rate": "mean",
            "stat_late": "mean",
            "inpatient_late": "mean",
            "routine_late": "mean",
            "mean_flow": "mean",
            "decision_ms": "mean",
        })

    schedule.to_csv(out_dir / "adaptive_q_schedule.csv", index=False)
    inst_metrics.to_csv(out_dir / "adaptive_q_instance_metrics.csv", index=False)
    summary_df.to_csv(out_dir / "adaptive_q_summary.csv", index=False)
    if by_regime is not None:
        by_regime.to_csv(out_dir / "adaptive_q_by_regime.csv", index=False)
    export_q(selector, out_dir)
    write_report(summary, by_regime, out_dir)

    print("Adaptive-Q evaluation completed.")
    print(summary_df.to_string(index=False))
    print(f"Outputs written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
