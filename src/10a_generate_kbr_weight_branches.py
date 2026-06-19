# -*- coding: utf-8 -*-
"""
10a_generate_kbr_weight_branches.py

Creates MILD and STRONG weighted versions of the exact optimal knowledge traces.

Input:
outputs/exact_knowledge/exact_knowledge_OPTIMAL_jobs.csv

Outputs:
outputs/kbr_inputs/exact_knowledge_OPTIMAL_jobs_mild.csv
outputs/kbr_inputs/exact_knowledge_OPTIMAL_jobs_strong.csv
"""

from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "outputs" / "exact_knowledge" / "exact_knowledge_OPTIMAL_jobs.csv"

OUT_DIR = ROOT / "outputs" / "kbr_inputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_MILD = OUT_DIR / "exact_knowledge_OPTIMAL_jobs_mild.csv"
OUT_STRONG = OUT_DIR / "exact_knowledge_OPTIMAL_jobs_strong.csv"


def normalize_priority_class(x):
    x = str(x).strip()

    low = x.lower()

    if low in ["stat", "acil", "urgent", "emergency"]:
        return "STAT"

    if low in ["inpatient", "yatan"]:
        return "inpatient"

    if low in ["routine", "ayaktan"]:
        return "routine"

    return x


def assign_weights(df, setting):
    df = df.copy()

    if "priority_class" not in df.columns:
        raise ValueError("Missing column: priority_class")

    df["priority_class"] = df["priority_class"].apply(normalize_priority_class)

    if setting == "mild":
        weights = {
            "STAT": 10,
            "inpatient": 3,
            "routine": 1,
        }
    elif setting == "strong":
        weights = {
            "STAT": 100,
            "inpatient": 10,
            "routine": 1,
        }
    else:
        raise ValueError(setting)

    df["priority_weight"] = df["priority_class"].map(weights)

    if df["priority_weight"].isna().any():
        bad = df.loc[df["priority_weight"].isna(), "priority_class"].unique()
        raise ValueError(f"Unknown priority_class values: {bad}")

    df["kbr_weight_setting"] = setting
    df["kbr_STAT_weight"] = weights["STAT"]
    df["kbr_inpatient_weight"] = weights["inpatient"]
    df["kbr_routine_weight"] = weights["routine"]

    return df


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT}")

    df = pd.read_csv(INPUT)

    print("Loaded:")
    print(INPUT)
    print(df.shape)

    mild = assign_weights(df, "mild")
    strong = assign_weights(df, "strong")

    mild.to_csv(OUT_MILD, index=False, encoding="utf-8-sig")
    strong.to_csv(OUT_STRONG, index=False, encoding="utf-8-sig")

    print("\nSaved:")
    print(OUT_MILD)
    print(OUT_STRONG)

    print("\nMILD priority weights:")
    print(mild.groupby("priority_class")["priority_weight"].first())

    print("\nSTRONG priority weights:")
    print(strong.groupby("priority_class")["priority_weight"].first())

    print("\nDone.")


if __name__ == "__main__":
    main()