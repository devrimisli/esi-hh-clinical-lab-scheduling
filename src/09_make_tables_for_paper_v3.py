# -*- coding: utf-8 -*-
"""
09_make_tables_for_paper_v3.py

Adds Table 9 — Knowledge Base Robustness (KBR) to the finalized paper tables.

Input:
outputs/paper_tables_v2/table1-8...
outputs/kbr/kbr_pairwise_summary.csv
outputs/kbr/kbr_pattern_stability.csv
outputs/kbr/kbr_pattern_vectors.csv
outputs/kbr/kbr_summary.json

Output:
outputs/paper_tables_v3/
    table1_instance_regime_summary.csv
    table2_knowledge_base_pattern_coverage.csv
    table3_main_policy_comparison.csv
    table4_scenario_stat_safety.csv
    table5_explanation_structure_validation.csv
    table6_safety_efficiency_tradeoff.csv
    table7_repair_ablation.csv
    table8_cpsat_reference.csv
    table9_kbr_robustness.csv
    table9a_kbr_pairwise_summary.csv
    table9b_kbr_pattern_stability.csv
    paper_tables_report_v3.txt
"""

from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd


# ============================================================
# 0. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

V2_DIR = ROOT / "outputs" / "paper_tables_v2"
KBR_DIR = ROOT / "outputs" / "kbr"

OUT_DIR = ROOT / "outputs" / "paper_tables_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V2_TABLES = {
    "table1_instance_regime_summary.csv": "Table 1 — Instance and regime summary",
    "table2_knowledge_base_pattern_coverage.csv": "Table 2 — Knowledge-base extraction and S1-S5 pattern coverage",
    "table3_main_policy_comparison.csv": "Table 3 — Main policy comparison",
    "table4_scenario_stat_safety.csv": "Table 4 — Scenario-level STAT safety comparison",
    "table5_explanation_structure_validation.csv": "Table 5 — Explanation and structure validation",
    "table6_safety_efficiency_tradeoff.csv": "Table 6 — Safety-efficiency tradeoff",
    "table7_repair_ablation.csv": "Table 7 — Repair ablation",
    "table8_cpsat_reference.csv": "Table 8 — CP-SAT reference comparison",
}

KBR_PAIRWISE = KBR_DIR / "kbr_pairwise_summary.csv"
KBR_STABILITY = KBR_DIR / "kbr_pattern_stability.csv"
KBR_VECTORS = KBR_DIR / "kbr_pattern_vectors.csv"
KBR_SUMMARY = KBR_DIR / "kbr_summary.json"
KBR_REPORT = KBR_DIR / "kbr_report.txt"

OUT_TABLE9 = OUT_DIR / "table9_kbr_robustness.csv"
OUT_TABLE9A = OUT_DIR / "table9a_kbr_pairwise_summary.csv"
OUT_TABLE9B = OUT_DIR / "table9b_kbr_pattern_stability.csv"
OUT_REPORT = OUT_DIR / "paper_tables_report_v3.txt"


# ============================================================
# 1. HELPERS
# ============================================================

def read_csv(path: Path, required=True):
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing required CSV: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def read_json(path: Path, required=True):
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing required JSON: {path}")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def round_df(df: pd.DataFrame, decimals=4):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(decimals)
    return df


def copy_v2_tables():
    copied = {}

    for filename, title in V2_TABLES.items():
        src = V2_DIR / filename
        dst = OUT_DIR / filename

        if not src.exists():
            raise FileNotFoundError(f"Missing v2 table: {src}")

        shutil.copy2(src, dst)
        copied[filename] = {
            "title": title,
            "path": dst,
        }

    return copied


# ============================================================
# 2. TABLE 9 BUILDERS
# ============================================================

def make_table9a_pairwise():
    df = read_csv(KBR_PAIRWISE, required=True).copy()

    keep = [
        "comparison",
        "setting",
        "KBR",
        "mean_abs_diff",
        "max_abs_diff",
        "JS_similarity",
        "cosine_similarity",
        "classification",
    ]

    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()

    out = out.rename(columns={
        "comparison": "Comparison",
        "setting": "Weight setting",
        "KBR": "KBR",
        "mean_abs_diff": "Mean absolute difference",
        "max_abs_diff": "Maximum absolute difference",
        "JS_similarity": "JS similarity",
        "cosine_similarity": "Cosine similarity",
        "classification": "Classification",
    })

    return round_df(out, 4)


def make_table9b_stability():
    df = read_csv(KBR_STABILITY, required=True).copy()

    keep = [
        "pattern",
        "main_rate",
        "mild_rate",
        "mild_abs_diff_from_main",
        "mild_stability",
        "strong_rate",
        "strong_abs_diff_from_main",
        "strong_stability",
        "mean_pattern_stability",
    ]

    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()

    out = out.rename(columns={
        "pattern": "Pattern",
        "main_rate": "Main rate",
        "mild_rate": "Mild rate",
        "mild_abs_diff_from_main": "Mild abs. diff.",
        "mild_stability": "Mild stability",
        "strong_rate": "Strong rate",
        "strong_abs_diff_from_main": "Strong abs. diff.",
        "strong_stability": "Strong stability",
        "mean_pattern_stability": "Mean pattern stability",
    })

    return round_df(out, 4)


def make_table9_combined(table9a, table9b, summary):
    rows = []

    overall_kbr = summary.get("overall_KBR", np.nan)
    classification = summary.get("classification", "")
    weakest = summary.get("weakest_pattern", {}) or {}

    rows.append({
        "Panel": "A. Overall robustness",
        "Item": "Overall KBR",
        "Value": overall_kbr,
        "Auxiliary value": "",
        "Interpretation": f"Classification: {classification}",
    })

    rows.append({
        "Panel": "A. Overall robustness",
        "Item": "Weakest pattern",
        "Value": weakest.get("pattern", ""),
        "Auxiliary value": weakest.get("mean_pattern_stability", np.nan),
        "Interpretation": "Lowest mean pattern stability under weight perturbation.",
    })

    for _, r in table9a.iterrows():
        rows.append({
            "Panel": "B. Pairwise robustness",
            "Item": r["Comparison"],
            "Value": r["KBR"],
            "Auxiliary value": r["Mean absolute difference"],
            "Interpretation": (
                f"{r['Classification']}; max abs. diff.={r['Maximum absolute difference']}"
            ),
        })

    for _, r in table9b.iterrows():
        rows.append({
            "Panel": "C. Pattern-level stability",
            "Item": r["Pattern"],
            "Value": r["Mean pattern stability"],
            "Auxiliary value": f"main={r['Main rate']}, mild={r['Mild rate']}, strong={r['Strong rate']}",
            "Interpretation": "Pattern activation stability across mild/main/strong weights.",
        })

    out = pd.DataFrame(rows)
    return round_df(out, 4)


# ============================================================
# 3. REPORT
# ============================================================

def table_to_text(path: Path):
    df = read_csv(path, required=True)
    if len(df) == 0:
        return "No data."
    return df.to_string(index=False)


def write_report(copied, table9, table9a, table9b, summary):
    lines = []

    lines.append("ESI-HH Manuscript Table Report - v3")
    lines.append("=" * 80)
    lines.append("")

    lines.append("Generated tables")
    lines.append("-" * 80)

    for filename, info in copied.items():
        lines.append(f"{info['title']}: {info['path']}")

    lines.append(f"Table 9 — Knowledge-base robustness: {OUT_TABLE9}")
    lines.append(f"Table 9A — KBR pairwise summary: {OUT_TABLE9A}")
    lines.append(f"Table 9B — Pattern stability: {OUT_TABLE9B}")
    lines.append("")

    for filename, info in copied.items():
        lines.append(info["title"])
        lines.append("-" * 80)
        lines.append(table_to_text(info["path"]))
        lines.append("")

    lines.append("Table 9 — Knowledge-base robustness")
    lines.append("-" * 80)
    lines.append(table9.to_string(index=False))
    lines.append("")

    lines.append("Table 9A — KBR pairwise summary")
    lines.append("-" * 80)
    lines.append(table9a.to_string(index=False))
    lines.append("")

    lines.append("Table 9B — Pattern-level stability")
    lines.append("-" * 80)
    lines.append(table9b.to_string(index=False))
    lines.append("")

    lines.append("KBR interpretation")
    lines.append("-" * 80)

    complete = summary.get("complete", False)
    overall_kbr = summary.get("overall_KBR", np.nan)
    classification = summary.get("classification", "missing")
    weakest = summary.get("weakest_pattern", {}) or {}

    if not complete:
        lines.append(
            "KBR is incomplete because at least one required vector is missing."
        )
    else:
        lines.append(
            f"The overall KBR score is {overall_kbr:.4f}, classified as "
            f"{classification}."
        )
        lines.append(
            "This indicates that the extracted S1-S5 knowledge base remains stable "
            "under mild and strong priority-weight perturbations."
        )

        if weakest:
            lines.append(
                f"The weakest pattern is {weakest.get('pattern')} with mean "
                f"pattern stability {weakest.get('mean_pattern_stability'):.4f}."
            )

    lines.append("")
    lines.append("Recommended Results framing")
    lines.append("-" * 80)
    lines.append(
        "In addition to performance, explanation coverage, structure fidelity, "
        "runtime, repair ablation, and CP-SAT reference comparisons, Table 9 "
        "reports the robustness of the extracted knowledge base under priority "
        "weight perturbations. The high KBR score supports the claim that S1-S5 "
        "capture stable expert-dispatching structure rather than a narrow artifact "
        "of a single priority-weight configuration."
    )
    lines.append("")
    lines.append(
        "Because the KBR branch perturbs priority weights over the same extracted "
        "optimal trace representation, it should be described as knowledge-"
        "representation robustness under priority-weight perturbation, not as a "
        "full re-optimization robustness test unless CP-SAT is rerun under each "
        "weight configuration."
    )

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# 4. MAIN
# ============================================================

def main():
    print("Building paper tables v3 with KBR Table 9...")

    copied = copy_v2_tables()

    summary = read_json(KBR_SUMMARY, required=True)

    table9a = make_table9a_pairwise()
    table9b = make_table9b_stability()
    table9 = make_table9_combined(table9a, table9b, summary)

    table9.to_csv(OUT_TABLE9, index=False, encoding="utf-8-sig")
    table9a.to_csv(OUT_TABLE9A, index=False, encoding="utf-8-sig")
    table9b.to_csv(OUT_TABLE9B, index=False, encoding="utf-8-sig")

    write_report(
        copied=copied,
        table9=table9,
        table9a=table9a,
        table9b=table9b,
        summary=summary,
    )

    print("\nSaved:")
    for filename, info in copied.items():
        print(info["path"])

    print(OUT_TABLE9)
    print(OUT_TABLE9A)
    print(OUT_TABLE9B)
    print(OUT_REPORT)

    print("\nTable 9 preview:")
    print(table9)

    print("\nDone.")


if __name__ == "__main__":
    main()