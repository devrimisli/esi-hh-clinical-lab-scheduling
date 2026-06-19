#!/usr/bin/env bash
set -euo pipefail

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
