# Phase 7BD — server runbook

New checkout, do not overwrite old reports. Reuse existing sample directory; do not regenerate full data. On user server:

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_world_roles
mkdir "$NEW"
unzip -q RAMP-D_Phase7BD_world_roles.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7bd_world_roles"
BASE="$ROOT/reports/phase7bc_relation/factual_external/manifest.json"
S="$ROOT/reports/phase7bc_converge/transition_labels"
OLD="$ROOT/reports/phase7bc_staged"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7bc_response_path_v3
SAMPLE="$DATA/sample20_clock_v1"
mkdir "$R"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```
Expected 204 pass, 5 deselected. Native no skip on its separate full regression (below).

## A: mandatory raw replay + return real sample files

```bash
python scripts/replay_response_sample_raw.py --manifest "$BASE" --sample-dir "$SAMPLE" --stride 10 --output "$R/raw_sample_audit.json"
```
Expected `BOUNDED_RAW_REPLAY_PASS_NOT_TRAINING_AUTHORIZATION`, 240 anchors, 5672 response rows if same file. Compare source/raw geometry, no unreported roster drops. A boundary discrepancy between the two floating-point geometry methods must be reviewed; do not relax tolerance to force a pass. Return complete sample20_clock_v1 (including summary, all three JSONL, sample JSON/PNG), and raw audit. Review images/geometry and resource scope before expansion. If sample folder missing, regenerate original commands from clock contract with same manifest in a new directory and adjust SAMPLE.

## B: diagnostic train after A review, not a weight promotion

```bash
python scripts/audit_response_path.py --labels "$SAMPLE/response_v3.jsonl" --summary "$SAMPLE/summary.json" --output "$R/v3_protected" --epochs 8 --protected-history
```
Reports 27 outputs: 9 per seed including protected oracle and protected proposal. Compare all original seven results as well as new `distribution_review` (mixture support NLL, time Brier and calibration intervals). The new frozen baseline is the diagnostic history model, not the original full frozen ordinary-start model. Check all existing cohorts, same available cohort, bootstrap. No claim of independent calibration or physical-world online learning. Keep review-only `.pt` for follow-up matched path sensitivity; do not install as default weights.

## C: independent local experiments (can run before B)

```bash
python scripts/probe_learned_queue_rollout.py --source "$S/source_runs.jsonl" --output "$R/declared_queue" --pairs 64
python scripts/audit_sc_critical_roles.py --report "$OLD/lazy_search/summary.json" --certificates "$OLD/curve_branch/certificates.json" --output "$R/critical_roles"
python scripts/probe_task_gradient_routes.py --task-dir "$OLD/task_heads" --certificates "$OLD/curve_branch/certificates.json" --output "$R/task_routes" --updates 8
```
Check declared source SHA256 against included report; 192 pairs per model, 0 vs 4 ticks. Role labels 104/85 in finite archived two-world tables, not trained ranker. Task smoke nine runs, AP stays 1 on small prior validation. No promotion.

## D: full regression before formal integration

```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
No skips. Return all R summaries/logs and new review-only checkpoint files, plus complete SAMPLE directory separately. Do not run 2000/1000 or full WOMD yet. A separate fresh dev and full raw resource/teacher contract are required. The current change does not connect actual GRU to REA or run SUMO/CARLA.
