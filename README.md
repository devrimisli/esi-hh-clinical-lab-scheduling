# ESI-HH: Exact-Schedule-Informed Expert Hybrid Heuristic

This repository contains the Python code accompanying the manuscript:

**Interpretable Expert Dispatching from Exact Schedules for Priority-Weighted Clinical Laboratory Scheduling**

The code implements the ESI-HH pipeline for priority-weighted clinical laboratory scheduling. Exact CP-SAT schedules are used only as offline knowledge-acquisition traces; the deployed policy is a deterministic, interpretable online dispatcher.

## Repository contents

```text
src/
  01_build_sample_level_dataset.py          Build sample/tube-level scheduling jobs from raw laboratory rows
  02_generate_instances3.py                 Generate scenario-based train/test/large instances
  02b_generate_exact_knowledge_instances.py Generate small exact knowledge-acquisition instances
  03b_solve_exact_knowledge_cpsat.py        Solve small instances with CP-SAT and retain proven-optimal traces
  06_build_esi_hh_dispatcher_v4L.py         Final ESI-HH-v4L online dispatcher
  06_build_esi_hh_dispatcher_v4R.py         Aggressive S5 repair ablation variant
  07b_run_adaptive_q_rule_selector.py       Adaptive-Q baseline used in the paper pipeline
  08_compare_esi_hh_vs_baselines_v2.py      Comparison and summary tables
  09_make_tables_for_paper_v3.py            Paper-table construction utilities
  10a_generate_kbr_weight_branches.py       Priority-weight perturbation branches for KBR
  10b_extract_kbr_vectors_direct.py         Direct extraction of S1-S5 vectors under perturbation
  10_kbr_test2.py                           Knowledge-base robustness analysis
  adaptive_q_rule_selector.py               Standalone Adaptive-Q baseline utility for generic CSV inputs

data/raw/
  README.md                                 Raw data are not included

outputs/
  README.md                                 Output directory placeholder

figures/
  figure1_pipeline.png
  figure2_online_dispatching_flow.png
  figure3_runtime_contrast.png
```

## Data availability

The raw clinical laboratory records are **not included** in this repository because they are derived from institutional hospital records and may contain sensitive operational and patient-related information. The scripts expect a local raw file at:

```text
data/raw/data.xlsx
```

The required input columns are listed in `docs/data_schema.md`.

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

## Reproduction workflow

After placing the institutional raw data file at `data/raw/data.xlsx`, run the scripts in the following order:

```bash
python src/01_build_sample_level_dataset.py
python src/02_generate_instances3.py
python src/02b_generate_exact_knowledge_instances.py
python src/03b_solve_exact_knowledge_cpsat.py
python src/06_build_esi_hh_dispatcher_v4L.py
python src/06_build_esi_hh_dispatcher_v4R.py
python src/07b_run_adaptive_q_rule_selector.py
python src/08_compare_esi_hh_vs_baselines_v2.py
python src/10a_generate_kbr_weight_branches.py
python src/10b_extract_kbr_vectors_direct.py
python src/10_kbr_test2.py
python src/09_make_tables_for_paper_v3.py
```

The scripts write intermediate and final results under `outputs/`.

## Important interpretation notes

- CP-SAT is used only for offline knowledge acquisition and time-limited reference comparison.
- ESI-HH-v4L is the final online dispatcher.
- ESI-HH-v4R is an aggressive local-repair ablation only.
- Priority weights are relative scheduling penalties, not clinical risk scores.
- Service times are deterministic service-time proxies derived from timestamps, not direct physical analyser processing times.
- Knowledge-base robustness (KBR) is interpreted as S1-S5 representation stability under priority-weight perturbation, not full robustness under all possible schedules or weights.

## Code availability statement

See `CODE_AVAILABILITY_STATEMENT.md` for a manuscript-ready code availability statement.

## License

A license should be selected before public release. A placeholder file is included as `LICENSE_PLACEHOLDER.txt`.
