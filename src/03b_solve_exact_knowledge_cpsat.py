# -*- coding: utf-8 -*-
"""
03b_solve_exact_knowledge_cpsat.py

ESI-HH / ESWA exact knowledge solver.

Purpose:
Solve small exact-knowledge instances with CP-SAT to obtain proven-optimal
optimization traces for S1-S5 expert pattern extraction.

Input:
outputs/instances/exact_knowledge_train/*.json
outputs/instances/exact_knowledge_test/*.json

Output:
outputs/exact_knowledge/
    exact_knowledge_solution_jobs.csv
    exact_knowledge_solution_summary.csv
    exact_knowledge_solver_log.csv
    exact_knowledge_OPTIMAL_jobs.csv
    exact_knowledge_OPTIMAL_summary.csv

Model:
- One interval per job.
- AddCumulative(intervals, demand=1, capacity=n_machines).
- Minimize sum_j w_j * T_j.
- Machine labels are reconstructed after solving.

Important:
Only OPTIMAL solutions should be used as exact knowledge-acquisition traces.
FEASIBLE solutions are saved but not used for S1-S5 extraction unless explicitly allowed.
"""

from pathlib import Path
import json
import time
import traceback
from typing import Dict, List, Any, Tuple

import pandas as pd
import numpy as np

try:
    from ortools.sat.python import cp_model
except ImportError as e:
    raise ImportError(
        "ortools is not installed in the active Python environment.\n"
        "Install it with:\n"
        "python -m pip install ortools\n"
    ) from e


# ============================================================
# 0. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INSTANCE_DIRS = {
    "exact_knowledge_train": ROOT / "outputs" / "instances" / "exact_knowledge_train",
    "exact_knowledge_test": ROOT / "outputs" / "instances" / "exact_knowledge_test",
}

OUT_DIR = ROOT / "outputs" / "exact_knowledge"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_JOBS = OUT_DIR / "exact_knowledge_solution_jobs.csv"
OUT_SUMMARY = OUT_DIR / "exact_knowledge_solution_summary.csv"
OUT_LOG = OUT_DIR / "exact_knowledge_solver_log.csv"

OUT_OPTIMAL_JOBS = OUT_DIR / "exact_knowledge_OPTIMAL_jobs.csv"
OUT_OPTIMAL_SUMMARY = OUT_DIR / "exact_knowledge_OPTIMAL_summary.csv"


# ============================================================
# 1. CONFIG
# ============================================================

TIME_LIMIT_BY_N = {
    10: 20,
    15: 30,
    20: 45,
}

DEFAULT_TIME_LIMIT_SEC = 45

NUM_WORKERS = 8
RANDOM_SEED = 42

OVERWRITE_OUTPUTS = True

# Pilot option:
# None = solve all 450 exact knowledge instances.
# 1 = solve one instance per split/regime/n group.
MAX_INSTANCES_PER_SPLIT_SCENARIO_N = None

# Example quick pilot:
# MAX_INSTANCES_PER_SPLIT_SCENARIO_N = 1


# ============================================================
# 2. HELPERS
# ============================================================

def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cp_status_name(status: int) -> str:
    status_map = {
        cp_model.OPTIMAL: "OPTIMAL",
        cp_model.FEASIBLE: "FEASIBLE",
        cp_model.INFEASIBLE: "INFEASIBLE",
        cp_model.MODEL_INVALID: "MODEL_INVALID",
        cp_model.UNKNOWN: "UNKNOWN",
    }
    return status_map.get(status, f"STATUS_{status}")


def time_limit_for_n(n_jobs: int) -> int:
    return TIME_LIMIT_BY_N.get(n_jobs, DEFAULT_TIME_LIMIT_SEC)


def compute_big_horizon(instance: Dict[str, Any]) -> int:
    jobs = instance["jobs"]

    max_release = max(int(j["release_time"]) for j in jobs)
    total_processing = sum(int(j["processing_time"]) for j in jobs)
    max_due = max(int(j["due_date"]) for j in jobs)
    max_due_allowance = max(int(j["due_allowance"]) for j in jobs)

    horizon = max(max_due, max_release + total_processing + max_due_allowance)
    horizon += 10

    return int(horizon)


def reconstruct_machine_assignment(
    job_rows: List[Dict[str, Any]],
    machines: List[str],
) -> List[Dict[str, Any]]:
    """
    Reconstruct machine labels from a cumulative-capacity schedule.

    The cumulative model enforces only the number of simultaneous jobs.
    Therefore, explicit analyzer labels are assigned greedily after solving.

    This does not alter the objective value.
    """

    if not job_rows:
        return job_rows

    rows = sorted(
        job_rows,
        key=lambda r: (r["start_time"], r["completion_time"], r["job_index"])
    )

    machine_available = {m: 0 for m in machines}
    assigned_rows = []

    for row in rows:
        s = int(row["start_time"])
        c = int(row["completion_time"])

        compatible = row.get("compatible_machines", machines)

        if isinstance(compatible, str):
            compatible = [x.strip() for x in compatible.split("|") if x.strip()]

        compatible = [m for m in compatible if m in machines]

        if not compatible:
            compatible = machines

        available_now = [m for m in compatible if machine_available[m] <= s]

        if available_now:
            selected_machine = min(
                available_now,
                key=lambda m: (machine_available[m], m)
            )
        else:
            selected_machine = min(
                compatible,
                key=lambda m: (machine_available[m], m)
            )
            row["machine_reconstruction_warning"] = 1

        machine_available[selected_machine] = c
        row["assigned_machine"] = selected_machine
        assigned_rows.append(row)

    assigned_rows = sorted(assigned_rows, key=lambda r: r["job_index"])
    return assigned_rows


def compute_machine_metrics(job_rows: List[Dict[str, Any]], machines: List[str]) -> Dict[str, Any]:
    if not job_rows:
        return {
            "machine_load_json": json.dumps({}),
            "machine_jobs_json": json.dumps({}),
            "machine_load_gap": np.nan,
            "machine_load_cv": np.nan,
        }

    df = pd.DataFrame(job_rows)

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
        machine_load.setdefault(m, 0)
        machine_jobs.setdefault(m, 0)

    loads = list(machine_load.values())

    load_gap = max(loads) - min(loads) if loads else np.nan
    load_cv = float(np.std(loads) / np.mean(loads)) if loads and np.mean(loads) > 0 else np.nan

    return {
        "machine_load_json": json.dumps(machine_load, ensure_ascii=False),
        "machine_jobs_json": json.dumps(machine_jobs, ensure_ascii=False),
        "machine_load_gap": load_gap,
        "machine_load_cv": load_cv,
    }


def summarize_solution_rows(
    instance: Dict[str, Any],
    job_rows: List[Dict[str, Any]],
    solver_status: str,
    objective_value: float,
    best_bound: float,
    wall_time: float,
    solve_time_real: float,
    n_branches: int,
    n_conflicts: int,
) -> Dict[str, Any]:

    df = pd.DataFrame(job_rows)

    n_jobs = len(df)
    machines = instance["machines"]

    if n_jobs == 0:
        return {
            "instance_id": instance["instance_id"],
            "split": instance["split"],
            "scenario": instance.get("scenario"),
            "regime": instance.get("regime", instance.get("scenario")),
            "capacity_regime": instance.get("capacity_regime"),
            "n_jobs": 0,
            "n_machines": len(machines),
            "status": solver_status,
            "objective_value": objective_value,
            "best_bound": best_bound,
            "solve_wall_time_reported": wall_time,
            "solve_time_real_sec": solve_time_real,
            "n_branches": n_branches,
            "n_conflicts": n_conflicts,
            "model_type": "cumulative_capacity_cp_sat_exact_knowledge",
        }

    total_weighted_tardiness = float(df["weighted_tardiness"].sum())
    total_tardiness = float(df["tardiness"].sum())
    mean_tardiness = float(df["tardiness"].mean())
    max_tardiness = float(df["tardiness"].max())
    late_rate = float((df["tardiness"] > 0).mean())

    stat_df = df[df["priority_class"] == "STAT"]
    inpatient_df = df[df["priority_class"] == "inpatient"]
    routine_df = df[df["priority_class"] == "routine"]

    def cls_metrics(prefix: str, g: pd.DataFrame) -> Dict[str, Any]:
        if len(g) == 0:
            return {
                f"{prefix}_n": 0,
                f"{prefix}_late_rate": np.nan,
                f"{prefix}_mean_tardiness": np.nan,
                f"{prefix}_total_tardiness": np.nan,
                f"{prefix}_total_weighted_tardiness": np.nan,
                f"{prefix}_max_tardiness": np.nan,
            }

        return {
            f"{prefix}_n": int(len(g)),
            f"{prefix}_late_rate": float((g["tardiness"] > 0).mean()),
            f"{prefix}_mean_tardiness": float(g["tardiness"].mean()),
            f"{prefix}_total_tardiness": float(g["tardiness"].sum()),
            f"{prefix}_total_weighted_tardiness": float(g["weighted_tardiness"].sum()),
            f"{prefix}_max_tardiness": float(g["tardiness"].max()),
        }

    machine_metrics = compute_machine_metrics(job_rows, machines)

    if np.isfinite(objective_value) and np.isfinite(best_bound):
        optimality_gap_abs = objective_value - best_bound
        optimality_gap_rel = optimality_gap_abs / max(1.0, abs(objective_value))
    else:
        optimality_gap_abs = np.nan
        optimality_gap_rel = np.nan

    is_proven_optimal = int(solver_status == "OPTIMAL")

    summary = {
        "instance_id": instance["instance_id"],
        "split": instance["split"],
        "scenario": instance.get("scenario"),
        "regime": instance.get("regime", instance.get("scenario")),
        "capacity_regime": instance.get("capacity_regime"),
        "n_jobs": n_jobs,
        "n_machines": len(machines),
        "status": solver_status,
        "is_proven_optimal": is_proven_optimal,
        "objective_value": objective_value,
        "best_bound": best_bound,
        "optimality_gap_abs": optimality_gap_abs,
        "optimality_gap_rel": optimality_gap_rel,
        "total_weighted_tardiness": total_weighted_tardiness,
        "total_tardiness": total_tardiness,
        "mean_tardiness": mean_tardiness,
        "max_tardiness": max_tardiness,
        "late_rate": late_rate,
        "solve_wall_time_reported": wall_time,
        "solve_time_real_sec": solve_time_real,
        "n_branches": n_branches,
        "n_conflicts": n_conflicts,
        "origin_release_time": instance.get("origin_release_time"),
        "weight_setting": instance.get("weight_setting"),
        "scenario_release_compression": instance.get("scenario_release_compression"),
        "due_STAT": instance["scenario_due_allowances_min"]["STAT"],
        "due_inpatient": instance["scenario_due_allowances_min"]["inpatient"],
        "due_routine": instance["scenario_due_allowances_min"]["routine"],
        "model_type": "cumulative_capacity_cp_sat_exact_knowledge",
    }

    summary.update(machine_metrics)
    summary.update(cls_metrics("STAT", stat_df))
    summary.update(cls_metrics("inpatient", inpatient_df))
    summary.update(cls_metrics("routine", routine_df))

    return summary


# ============================================================
# 3. CP-SAT MODEL
# ============================================================

def solve_instance(instance: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    instance_id = instance["instance_id"]
    split = instance["split"]
    scenario = instance.get("scenario")
    regime = instance.get("regime", scenario)
    capacity_regime = instance.get("capacity_regime")

    jobs = instance["jobs"]
    machines = instance["machines"]

    n_jobs = len(jobs)
    n_machines = len(machines)

    time_limit = time_limit_for_n(n_jobs)
    horizon = compute_big_horizon(instance)

    model = cp_model.CpModel()

    starts = {}
    ends = {}
    intervals = {}
    tardiness = {}

    for j_idx, job in enumerate(jobs):
        r_j = int(job["release_time"])
        p_j = int(job["processing_time"])
        d_j = int(job["due_date"])

        starts[j_idx] = model.NewIntVar(0, horizon, f"s_{j_idx}")
        ends[j_idx] = model.NewIntVar(0, horizon, f"c_{j_idx}")

        intervals[j_idx] = model.NewIntervalVar(
            starts[j_idx],
            p_j,
            ends[j_idx],
            f"interval_{j_idx}"
        )

        model.Add(starts[j_idx] >= r_j)

        tardiness[j_idx] = model.NewIntVar(0, horizon, f"T_{j_idx}")
        model.Add(tardiness[j_idx] >= ends[j_idx] - d_j)
        model.Add(tardiness[j_idx] >= 0)

    demands = [1 for _ in range(n_jobs)]

    model.AddCumulative(
        [intervals[j] for j in range(n_jobs)],
        demands,
        n_machines
    )

    objective_terms = []

    for j_idx, job in enumerate(jobs):
        w_j = int(job["priority_weight"])
        objective_terms.append(w_j * tardiness[j_idx])

    model.Minimize(sum(objective_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = NUM_WORKERS
    solver.parameters.random_seed = RANDOM_SEED
    solver.parameters.log_search_progress = False

    start_clock = time.perf_counter()
    status = solver.Solve(model)
    solve_time_real = time.perf_counter() - start_clock

    status_name = cp_status_name(status)

    objective_value = np.nan
    best_bound = np.nan

    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        objective_value = float(solver.ObjectiveValue())
        best_bound = float(solver.BestObjectiveBound())

    job_rows = []

    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        for j_idx, job in enumerate(jobs):
            s_val = int(solver.Value(starts[j_idx]))
            c_val = int(solver.Value(ends[j_idx]))
            t_val = int(solver.Value(tardiness[j_idx]))

            w_j = int(job["priority_weight"])
            p_j = int(job["processing_time"])
            d_j = int(job["due_date"])
            r_j = int(job["release_time"])

            compatible = job.get("compatible_machines", machines)

            row = {
                "instance_id": instance_id,
                "split": split,
                "scenario": scenario,
                "regime": regime,
                "capacity_regime": capacity_regime,
                "n_machines": n_machines,
                "job_index": int(job["job_index"]),
                "job_id": job["job_id"],
                "ornekno": job.get("ornekno"),
                "tup_adi": job.get("tup_adi"),
                "priority_class": job["priority_class"],
                "priority_weight": w_j,
                "release_time": r_j,
                "processing_time": p_j,
                "due_date": d_j,
                "due_allowance": int(job["due_allowance"]),
                "compatible_machines": " | ".join(compatible) if isinstance(compatible, list) else str(compatible),
                "assigned_machine": None,
                "start_time": s_val,
                "completion_time": c_val,
                "tardiness": t_val,
                "weighted_tardiness": w_j * t_val,
                "flow_time": c_val - r_j,
                "lateness": c_val - d_j,
                "is_late": int(t_val > 0),
                "observed_device": job.get("observed_device"),
                "row_count": job.get("row_count"),
                "n_tests": job.get("n_tests"),
                "solver_status": status_name,
                "is_proven_optimal": int(status_name == "OPTIMAL"),
                "model_type": "cumulative_capacity_cp_sat_exact_knowledge",
                "machine_reconstruction_warning": 0,
            }

            job_rows.append(row)

        job_rows = reconstruct_machine_assignment(job_rows, machines)

    summary_row = summarize_solution_rows(
        instance=instance,
        job_rows=job_rows,
        solver_status=status_name,
        objective_value=objective_value,
        best_bound=best_bound,
        wall_time=float(solver.WallTime()),
        solve_time_real=float(solve_time_real),
        n_branches=int(solver.NumBranches()),
        n_conflicts=int(solver.NumConflicts()),
    )

    log_row = {
        "instance_id": instance_id,
        "split": split,
        "scenario": scenario,
        "regime": regime,
        "capacity_regime": capacity_regime,
        "n_jobs": n_jobs,
        "n_machines": n_machines,
        "horizon": horizon,
        "time_limit_sec": time_limit,
        "status": status_name,
        "is_proven_optimal": int(status_name == "OPTIMAL"),
        "objective_value": objective_value,
        "best_bound": best_bound,
        "optimality_gap_abs": (
            objective_value - best_bound
            if np.isfinite(objective_value) and np.isfinite(best_bound)
            else np.nan
        ),
        "optimality_gap_rel": (
            (objective_value - best_bound) / max(1.0, abs(objective_value))
            if np.isfinite(objective_value) and np.isfinite(best_bound)
            else np.nan
        ),
        "solve_wall_time_reported": float(solver.WallTime()),
        "solve_time_real_sec": float(solve_time_real),
        "n_branches": int(solver.NumBranches()),
        "n_conflicts": int(solver.NumConflicts()),
        "model_type": "cumulative_capacity_cp_sat_exact_knowledge",
        "error": "",
    }

    return job_rows, summary_row, log_row


# ============================================================
# 4. INSTANCE COLLECTION
# ============================================================

def parse_instance_key(path: Path) -> Tuple[str, str, int]:
    stem = path.stem
    parts = stem.split("__")

    split = path.parent.name
    regime = parts[1]

    n_part = [p for p in parts if p.startswith("n")][0]
    n = int(n_part.replace("n", ""))

    return split, regime, n


def collect_instance_files() -> List[Path]:
    files = []

    for split, d in INSTANCE_DIRS.items():
        if not d.exists():
            raise FileNotFoundError(f"Missing instance directory: {d}")

        split_files = sorted(d.glob("*.json"))
        print(f"{split}: {len(split_files)} json files")

        if MAX_INSTANCES_PER_SPLIT_SCENARIO_N is None:
            files.extend(split_files)
        else:
            groups = {}

            for path in split_files:
                split_name, regime, n = parse_instance_key(path)
                key = (split_name, regime, n)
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


# ============================================================
# 5. MAIN
# ============================================================

def main():
    if OVERWRITE_OUTPUTS:
        for p in [OUT_JOBS, OUT_SUMMARY, OUT_LOG, OUT_OPTIMAL_JOBS, OUT_OPTIMAL_SUMMARY]:
            if p.exists():
                p.unlink()

    instance_files = collect_instance_files()

    all_job_rows = []
    all_summary_rows = []
    all_log_rows = []

    print(f"\nTotal exact knowledge instances to solve: {len(instance_files)}")

    for idx, path in enumerate(instance_files, start=1):
        print(f"\n[{idx}/{len(instance_files)}] Solving {path.name}")

        try:
            instance = read_json(path)

            job_rows, summary_row, log_row = solve_instance(instance)

            all_job_rows.extend(job_rows)
            all_summary_rows.append(summary_row)
            all_log_rows.append(log_row)

            print(
                f"  status={log_row['status']} "
                f"obj={log_row['objective_value']} "
                f"bound={log_row['best_bound']} "
                f"gap={log_row['optimality_gap_rel']} "
                f"time={log_row['solve_time_real_sec']:.2f}s"
            )

        except Exception as e:
            err = traceback.format_exc()

            print(f"  ERROR: {e}")

            log_row = {
                "instance_id": path.stem,
                "split": path.parent.name,
                "scenario": "",
                "regime": "",
                "capacity_regime": "",
                "n_jobs": np.nan,
                "n_machines": np.nan,
                "horizon": np.nan,
                "time_limit_sec": np.nan,
                "status": "ERROR",
                "is_proven_optimal": 0,
                "objective_value": np.nan,
                "best_bound": np.nan,
                "optimality_gap_abs": np.nan,
                "optimality_gap_rel": np.nan,
                "solve_wall_time_reported": np.nan,
                "solve_time_real_sec": np.nan,
                "n_branches": np.nan,
                "n_conflicts": np.nan,
                "model_type": "cumulative_capacity_cp_sat_exact_knowledge",
                "error": err,
            }

            all_log_rows.append(log_row)

        if idx % 25 == 0:
            pd.DataFrame(all_job_rows).to_csv(OUT_JOBS, index=False, encoding="utf-8-sig")
            pd.DataFrame(all_summary_rows).to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
            pd.DataFrame(all_log_rows).to_csv(OUT_LOG, index=False, encoding="utf-8-sig")
            print("  incremental save done")

    jobs_df = pd.DataFrame(all_job_rows)
    summary_df = pd.DataFrame(all_summary_rows)
    log_df = pd.DataFrame(all_log_rows)

    jobs_df.to_csv(OUT_JOBS, index=False, encoding="utf-8-sig")
    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    log_df.to_csv(OUT_LOG, index=False, encoding="utf-8-sig")

    if len(summary_df) > 0:
        optimal_ids = set(
            summary_df.loc[summary_df["status"] == "OPTIMAL", "instance_id"]
            .astype(str)
            .tolist()
        )

        optimal_summary_df = summary_df[summary_df["instance_id"].isin(optimal_ids)].copy()
        optimal_jobs_df = jobs_df[jobs_df["instance_id"].isin(optimal_ids)].copy()

        optimal_summary_df.to_csv(OUT_OPTIMAL_SUMMARY, index=False, encoding="utf-8-sig")
        optimal_jobs_df.to_csv(OUT_OPTIMAL_JOBS, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(OUT_OPTIMAL_SUMMARY, index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(OUT_OPTIMAL_JOBS, index=False, encoding="utf-8-sig")

    print("\nSaved:")
    print(OUT_JOBS)
    print(OUT_SUMMARY)
    print(OUT_LOG)
    print(OUT_OPTIMAL_JOBS)
    print(OUT_OPTIMAL_SUMMARY)

    print("\nStatus counts:")
    if len(summary_df) > 0 and "status" in summary_df.columns:
        print(summary_df["status"].value_counts(dropna=False))

    print("\nOPTIMAL count by split/scenario/n:")
    if len(summary_df) > 0:
        print(
            summary_df
            .groupby(["split", "scenario", "n_jobs"])["status"]
            .value_counts()
        )

    print("\nGap by n:")
    if len(summary_df) > 0 and "optimality_gap_rel" in summary_df.columns:
        print(
            summary_df
            .groupby(["n_jobs"])["optimality_gap_rel"]
            .agg(["count", "mean", "median", "min", "max"])
        )

    print("\nSolve time by n:")
    if len(summary_df) > 0:
        print(
            summary_df
            .groupby(["n_jobs"])["solve_time_real_sec"]
            .agg(["count", "mean", "median", "min", "max"])
        )

    print("\nObjective by scenario:")
    if len(summary_df) > 0:
        print(
            summary_df
            .groupby(["scenario", "capacity_regime", "n_machines"])["total_weighted_tardiness"]
            .agg(["count", "mean", "median", "min", "max"])
        )

    print("\nMachine reconstruction warnings:")
    if len(jobs_df) > 0 and "machine_reconstruction_warning" in jobs_df.columns:
        print(jobs_df["machine_reconstruction_warning"].value_counts(dropna=False))

    print("\nDone.")


if __name__ == "__main__":
    main()