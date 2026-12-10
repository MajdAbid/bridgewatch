#!/bin/sh
# Rebuild every headline number from the saved per-site features in bridges/*.npz (no accounts, no downloads).
# About 40 min on a laptop CPU. Outputs overwrite labels/*.json|csv; `git diff --stat labels` shows what moved.
set -e
PY=${PY:-python3}
$PY site_model.py                    # detector: out-of-fold AUC per subgroup -> labels/site_eval.json, site_scores.csv
$PY experiments.py all+naip+s1       # operating numbers (precision / recall) -> labels/experiments.json
$PY onset_model.py                   # per-year activity -> labels/activity.csv, onset_eval.json
$PY monitor.py                       # final score, bands, status -> labels/site_scores.csv, monitor_eval.json
$PY bootstrap_ci.py                  # 90 % intervals -> labels/ci.json
$PY export_csv.py                   # one row per site -> data/projectwatch.csv
$PY figures.py                       # reference-project chart -> figures/gantt.png
