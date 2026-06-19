# -*- coding: utf-8 -*-
"""
10_kbr_test.py

Clean full version.

ESI-HH / ESWA Knowledge Base Robustness test.

Purpose:
Evaluate whether the extracted S1-S5 expert knowledge base is stable under
priority-weight perturbations.

Expected folders:
    outputs/patterns_v4/
    outputs/patterns_v4_mild/
    outputs/patterns_v4_strong/

Accepted vector formats:
    1) Direct vector JSON:
       {"S1": ..., "S2": ..., "S3": ..., "S4": ..., "S5": ...}

    2) Full patterns.json:
       {
         "patterns": {
           "S1": {"activation_rate": ...},
           ...
         }
       }

Outputs:
    outputs/kbr/kbr_pattern_vectors.csv
    outputs/kbr/kbr_pairwise_summary.csv
    outputs/kbr/kbr_pattern_stability.csv
    outputs/kbr/kbr_summary.json
    outputs/kbr/kbr_report.txt
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


# ============================================================
# 0. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = ROOT / "outputs" / "kbr"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PATTERN_DIRS = {
    "mild": ROOT / "outputs" / "patterns_v4_mild",
    "main": ROOT / "outputs" / "patterns_v4",
    "strong": ROOT / "outputs" / "patterns_v4_strong",
}

OUT_PATTERN_VECTORS = OUT_DIR / "kbr_pattern_vectors.csv"
OUT_PAIRWISE = OUT_DIR / "kbr_pairwise_summary.csv"
OUT_PATTERN_STABILITY = OUT_DIR / "kbr_pattern_stability.csv"
OUT_SUMMARY_JSON = OUT_DIR / "kbr_summary.json"
OUT_REPORT = OUT_DIR / "kbr_report.txt"


# ============================================================
# 1. CONFIG
# ============================================================

PATTERN_KEYS = ["S1", "S2", "S3", "S4", "S5"]

WEIGHT_SETTINGS = {
    "mild": {
        "STAT": 10,
        "inpatient": 3,
        "routine": 1,
        "description": "Mild priority contrast",
    },
    "main": {
        "STAT": 50,
        "inpatient": 10,
        "routine": 1,
        "description": "Main priority contrast",
    },
    "strong": {
        "STAT": 100,
        "inpatient": 10,
        "routine": 1,
        "description": "Strong priority contrast",
    },
}

ROBUST_THRESHOLD = 0.90
MODERATE_THRESHOLD = 0.80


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


def write_json(path: Path, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# 3. VECTOR DISCOVERY
# ============================================================

def candidate_files_for_setting(setting: str):
    """
    Returns priority-ordered candidate files for a setting.
    """

    d = PATTERN_DIRS[setting]

    specific = [
        d / f"pattern_vector_{setting}.json",
        d / "pattern_vector_main.json",
        d / "pattern_vector.json",
        d / "patterns.json",
    ]

    candidates = []

    for p in specific:
        if p not in candidates:
            candidates.append(p)

    if d.exists():
        for p in sorted(d.glob("pattern_vector*.json")):
            if p not in candidates:
                candidates.append(p)

        for p in sorted(d.glob("*patterns*.json")):
            if p not in candidates:
                candidates.append(p)

    return candidates


def can_read_pattern_vector(path: Path):
    """
    Checks if file can be interpreted as S1-S5 vector.
    """

    try:
        d = read_json(path)

        # Direct vector case
        if all(k in d for k in PATTERN_KEYS):
            return True

        # Full patterns.json case
        if "patterns" in d:
            patterns = d["patterns"]

            if all(k in patterns for k in PATTERN_KEYS):
                return all(
                    "activation_rate" in patterns[k]
                    for k in PATTERN_KEYS
                )

        return False

    except Exception:
        return False


def discover_vector_file(setting: str):
    candidates = candidate_files_for_setting(setting)

    for p in candidates:
        if p.exists() and can_read_pattern_vector(p):
            return p, candidates

    return None, candidates


def read_pattern_vector(path: Path) -> dict:
    """
    Reads either:
    1) direct vector:
       {"S1": ..., "S2": ..., "S3": ..., "S4": ..., "S5": ...}

    or:
    2) full patterns.json:
       {"patterns": {"S1": {"activation_rate": ...}, ...}}
    """

    d = read_json(path)

    if all(k in d for k in PATTERN_KEYS):
        return {
            k: float(d[k])
            for k in PATTERN_KEYS
        }

    if "patterns" in d:
        patterns = d["patterns"]

        out = {}

        for k in PATTERN_KEYS:
            if k not in patterns:
                raise ValueError(f"Missing {k} in patterns.json: {path}")

            if "activation_rate" not in patterns[k]:
                raise ValueError(f"Missing activation_rate for {k}: {path}")

            out[k] = float(patterns[k]["activation_rate"])

        return out

    raise ValueError(
        f"Cannot read S1-S5 vector from {path}. "
        f"Expected direct pattern_vector JSON or full patterns.json."
    )


def load_available_vectors():
    vectors = {}
    vector_paths = {}
    missing = {}
    searched = {}

    for setting in ["mild", "main", "strong"]:
        path, candidates = discover_vector_file(setting)

        searched[setting] = [str(p) for p in candidates]

        if path is None:
            vectors[setting] = None
            vector_paths[setting] = None
            missing[setting] = True
        else:
            vectors[setting] = read_pattern_vector(path)
            vector_paths[setting] = path
            missing[setting] = False

    return vectors, vector_paths, missing, searched


# ============================================================
# 4. METRICS
# ============================================================

def vector_to_array(d: dict) -> np.ndarray:
    return np.asarray(
        [float(d[k]) for k in PATTERN_KEYS],
        dtype=float,
    )


def kbr_score(main_vec: np.ndarray, other_vec: np.ndarray) -> float:
    """
    KBR(q) = 1 - mean(|S_main - S_q|)
    """
    return float(1.0 - np.mean(np.abs(main_vec - other_vec)))


def mean_abs_diff(main_vec: np.ndarray, other_vec: np.ndarray) -> float:
    return float(np.mean(np.abs(main_vec - other_vec)))


def max_abs_diff(main_vec: np.ndarray, other_vec: np.ndarray) -> float:
    return float(np.max(np.abs(main_vec - other_vec)))


def cosine_similarity(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    denom = np.linalg.norm(p) * np.linalg.norm(q)

    if denom <= 0:
        return np.nan

    return float(np.dot(p, q) / denom)


def jensen_shannon_similarity(p, q):
    """
    Auxiliary structure-similarity score.
    Primary robustness metric is KBR.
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

        if not np.any(mask):
            return 0.0

        return np.sum(a[mask] * np.log(a[mask] / b[mask]))

    jsd = 0.5 * kl(p, m) + 0.5 * kl(q, m)

    return float(1.0 - jsd)


def classify_kbr(kbr):
    if pd.isna(kbr):
        return "missing"

    if kbr >= ROBUST_THRESHOLD:
        return "robust"

    if kbr >= MODERATE_THRESHOLD:
        return "moderately_stable"

    return "priority_sensitive_or_unstable"


# ============================================================
# 5. TABLE BUILDERS
# ============================================================

def make_pattern_vectors_table(vectors, vector_paths):
    rows = []

    for setting in ["mild", "main", "strong"]:
        v = vectors.get(setting)
        path = vector_paths.get(setting)

        row = {
            "setting": setting,
            "STAT_weight": WEIGHT_SETTINGS[setting]["STAT"],
            "inpatient_weight": WEIGHT_SETTINGS[setting]["inpatient"],
            "routine_weight": WEIGHT_SETTINGS[setting]["routine"],
            "description": WEIGHT_SETTINGS[setting]["description"],
            "vector_file": str(path) if path else "",
            "available": int(v is not None),
        }

        for k in PATTERN_KEYS:
            row[k] = float(v[k]) if v is not None else np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def make_pairwise_summary(vectors):
    rows = []

    main = vectors.get("main")

    if main is None:
        for setting in ["mild", "strong"]:
            rows.append({
                "comparison": f"{setting}_vs_main",
                "setting": setting,
                "KBR": np.nan,
                "mean_abs_diff": np.nan,
                "max_abs_diff": np.nan,
                "JS_similarity": np.nan,
                "cosine_similarity": np.nan,
                "classification": "missing_main_vector",
            })

        return pd.DataFrame(rows)

    main_arr = vector_to_array(main)

    for setting in ["mild", "strong"]:
        other = vectors.get(setting)

        if other is None:
            rows.append({
                "comparison": f"{setting}_vs_main",
                "setting": setting,
                "KBR": np.nan,
                "mean_abs_diff": np.nan,
                "max_abs_diff": np.nan,
                "JS_similarity": np.nan,
                "cosine_similarity": np.nan,
                "classification": "missing_vector",
            })

            continue

        other_arr = vector_to_array(other)

        kbr = kbr_score(main_arr, other_arr)

        rows.append({
            "comparison": f"{setting}_vs_main",
            "setting": setting,
            "KBR": kbr,
            "mean_abs_diff": mean_abs_diff(main_arr, other_arr),
            "max_abs_diff": max_abs_diff(main_arr, other_arr),
            "JS_similarity": jensen_shannon_similarity(main_arr, other_arr),
            "cosine_similarity": cosine_similarity(main_arr, other_arr),
            "classification": classify_kbr(kbr),
        })

    return pd.DataFrame(rows)


def make_pattern_stability(vectors):
    rows = []

    main = vectors.get("main")

    for pattern in PATTERN_KEYS:
        row = {
            "pattern": pattern,
            "main_rate": float(main[pattern]) if main is not None else np.nan,
        }

        stabilities = []

        for setting in ["mild", "strong"]:
            other = vectors.get(setting)

            if main is None or other is None:
                row[f"{setting}_rate"] = np.nan
                row[f"{setting}_abs_diff_from_main"] = np.nan
                row[f"{setting}_stability"] = np.nan
            else:
                diff = abs(float(main[pattern]) - float(other[pattern]))
                stability = 1.0 - diff

                row[f"{setting}_rate"] = float(other[pattern])
                row[f"{setting}_abs_diff_from_main"] = diff
                row[f"{setting}_stability"] = stability

                stabilities.append(stability)

        row["mean_pattern_stability"] = (
            float(np.mean(stabilities))
            if stabilities
            else np.nan
        )

        rows.append(row)

    return pd.DataFrame(rows)


def make_summary_json(vectors, vector_paths, missing, searched, pairwise, stability):
    available_kbr = pairwise["KBR"].dropna().tolist()

    overall_kbr = (
        float(np.mean(available_kbr))
        if len(available_kbr) > 0
        else np.nan
    )

    complete = bool(
        vectors.get("mild") is not None
        and vectors.get("main") is not None
        and vectors.get("strong") is not None
    )

    weakest_pattern = None

    if len(stability) > 0 and stability["mean_pattern_stability"].notna().any():
        weakest = stability.sort_values("mean_pattern_stability").iloc[0]

        weakest_pattern = {
            "pattern": weakest["pattern"],
            "mean_pattern_stability": float(weakest["mean_pattern_stability"]),
        }

    return {
        "complete": complete,
        "overall_KBR": overall_kbr,
        "classification": classify_kbr(overall_kbr),
        "thresholds": {
            "robust": ROBUST_THRESHOLD,
            "moderately_stable": MODERATE_THRESHOLD,
        },
        "available_vectors": {
            k: str(v) if v else None
            for k, v in vector_paths.items()
        },
        "missing": missing,
        "searched_files": searched,
        "weight_settings": WEIGHT_SETTINGS,
        "pattern_keys": PATTERN_KEYS,
        "pairwise": pairwise.to_dict(orient="records"),
        "weakest_pattern": weakest_pattern,
    }


# ============================================================
# 6. REPORT
# ============================================================

def write_report(pattern_vectors, pairwise, stability, summary):
    lines = []

    lines.append("ESI-HH Knowledge Base Robustness Report")
    lines.append("=" * 80)
    lines.append("")

    lines.append("Purpose")
    lines.append("-" * 80)
    lines.append(
        "This report evaluates whether the extracted S1-S5 expert knowledge base "
        "is stable under priority-weight perturbations."
    )
    lines.append("")

    lines.append("KBR definition")
    lines.append("-" * 80)
    lines.append("KBR(q) = 1 - (1/5) * Σ_s |S_main(s) - S_q(s)|")
    lines.append("where s ∈ {S1, S2, S3, S4, S5}.")
    lines.append("")

    lines.append("Weight settings")
    lines.append("-" * 80)

    for setting, cfg in WEIGHT_SETTINGS.items():
        lines.append(
            f"{setting.upper()}: "
            f"STAT={cfg['STAT']}, "
            f"inpatient={cfg['inpatient']}, "
            f"routine={cfg['routine']} "
            f"({cfg['description']})"
        )

    lines.append("")

    lines.append("Vector availability")
    lines.append("-" * 80)

    for setting in ["mild", "main", "strong"]:
        status = "MISSING" if summary["missing"][setting] else "AVAILABLE"
        path = summary["available_vectors"][setting]
        lines.append(f"{setting.upper()}: {status} | {path if path else ''}")

    lines.append("")

    lines.append("Pattern vectors")
    lines.append("-" * 80)
    lines.append(pattern_vectors.to_string(index=False))
    lines.append("")

    lines.append("Pairwise KBR summary")
    lines.append("-" * 80)
    lines.append(pairwise.to_string(index=False))
    lines.append("")

    lines.append("Pattern-level stability")
    lines.append("-" * 80)
    lines.append(stability.to_string(index=False))
    lines.append("")

    lines.append("Overall conclusion")
    lines.append("-" * 80)

    if not summary["complete"]:
        lines.append(
            "KBR is not complete because at least one required vector is missing."
        )
        lines.append("")
        lines.append("Required folders:")
        lines.append("MAIN   : outputs/patterns_v4/")
        lines.append("MILD   : outputs/patterns_v4_mild/")
        lines.append("STRONG : outputs/patterns_v4_strong/")
        lines.append("")
        lines.append("Searched files:")

        for setting in ["mild", "main", "strong"]:
            lines.append(f"{setting.upper()} searched:")

            for p in summary["searched_files"][setting]:
                lines.append(f"  - {p}")

        lines.append("")
        lines.append(
            "If MILD/STRONG are still missing, rerun 05_extract_expert_patterns.py "
            "with --out_dir pointing exactly to outputs/patterns_v4_mild and "
            "outputs/patterns_v4_strong."
        )

    else:
        lines.append(f"Overall KBR = {summary['overall_KBR']:.4f}")
        lines.append(f"Classification = {summary['classification']}")

        if summary["classification"] == "robust":
            lines.append(
                "The S1-S5 knowledge base is robust under the tested priority-weight "
                "perturbations."
            )
        elif summary["classification"] == "moderately_stable":
            lines.append(
                "The S1-S5 knowledge base is moderately stable. Observed differences "
                "should be interpreted as priority-sensitive adaptation."
            )
        else:
            lines.append(
                "The S1-S5 knowledge base is sensitive to priority-weight changes and "
                "should not be claimed as weight-robust without qualification."
            )

        if summary["weakest_pattern"] is not None:
            lines.append(
                f"Weakest pattern: {summary['weakest_pattern']['pattern']} "
                f"(mean stability={summary['weakest_pattern']['mean_pattern_stability']:.4f})."
            )

    lines.append("")
    lines.append("Generated outputs")
    lines.append("-" * 80)
    lines.append(str(OUT_PATTERN_VECTORS))
    lines.append(str(OUT_PAIRWISE))
    lines.append(str(OUT_PATTERN_STABILITY))
    lines.append(str(OUT_SUMMARY_JSON))
    lines.append(str(OUT_REPORT))

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# 7. MAIN
# ============================================================

def main():
    print("Running clean KBR test...")

    vectors, vector_paths, missing, searched = load_available_vectors()

    print("\nVector availability:")
    for setting in ["mild", "main", "strong"]:
        print(
            f"{setting.upper()}: "
            f"{'MISSING' if missing[setting] else 'AVAILABLE'} | "
            f"{vector_paths[setting]}"
        )

    pattern_vectors = make_pattern_vectors_table(vectors, vector_paths)
    pairwise = make_pairwise_summary(vectors)
    stability = make_pattern_stability(vectors)

    summary = make_summary_json(
        vectors=vectors,
        vector_paths=vector_paths,
        missing=missing,
        searched=searched,
        pairwise=pairwise,
        stability=stability,
    )

    pattern_vectors.to_csv(
        OUT_PATTERN_VECTORS,
        index=False,
        encoding="utf-8-sig",
    )

    pairwise.to_csv(
        OUT_PAIRWISE,
        index=False,
        encoding="utf-8-sig",
    )

    stability.to_csv(
        OUT_PATTERN_STABILITY,
        index=False,
        encoding="utf-8-sig",
    )

    write_json(OUT_SUMMARY_JSON, summary)

    write_report(
        pattern_vectors=pattern_vectors,
        pairwise=pairwise,
        stability=stability,
        summary=summary,
    )

    print("\nSaved:")
    print(OUT_PATTERN_VECTORS)
    print(OUT_PAIRWISE)
    print(OUT_PATTERN_STABILITY)
    print(OUT_SUMMARY_JSON)
    print(OUT_REPORT)

    print("\nPattern vectors:")
    print(pattern_vectors)

    print("\nPairwise KBR:")
    print(pairwise)

    print("\nPattern stability:")
    print(stability)

    print("\nOverall:")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default))

    print("\nDone.")


if __name__ == "__main__":
    main()