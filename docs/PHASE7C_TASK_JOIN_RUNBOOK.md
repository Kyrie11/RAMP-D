# Phase 7C Task Join — server reproduction

Base: the correctly uploaded Task Value source (866 hashes); the matching server result includes 363 passed / 15 deselected. This release is a declared-model integration, NOT formal REA/SC training or physical authorization. No paper, trained weight, DIST or Native C++ change.

## Setup (same Git worktree)
```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
git pull --ff-only
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PREV="$ROOT/reports/phase7c_robust_bridge"
LAST="$ROOT/reports/phase7c_task_value"
R="$ROOT/reports/phase7c_task_join"
mkdir -p "$R"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
PERSISTENT_RUN="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK_RUN="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
BASE_RUN="$ROOT/reports/local_radial_7"
```
Use fresh output directories. Preserve failed reports. No need to redo the 96 old V2 comparisons, raw labels, or repeated CARLA calibration.

## Re-audit the matching server data
```bash
python scripts/audit_task_value_join.py --source "$LAST" --output "$R/server_audit.json"
python scripts/probe_dynamic_blockers.py --source "$LAST/dynamic_v2_12" --output "$R/blockers.json"
python scripts/probe_dynamic_history_value.py --output "$R/history_pair.json"
python scripts/probe_task_dependency.py --output "$R/task_dependency.json"
```
Expected: 88/88 non-Fixed traces equal (8 are Cheap itself); 40 matched candidate records, 20 distinct across budgets. History pair: 5 nonzero scores, same order, not a learned benefit. The dependency probe is an exact finite safe-WAIT game, not a continuous route certificate.

## Return family: first try finer verification, not prediction
```bash
python scripts/probe_resource_clearance_join.py --source "$LAST/dynamic_v2_12" --budget 45 --max-checks 64 --output "$R/return_fine"
```
Local result: original task digest unchanged, fine same-bank 9 checks / 10 integrations, full staged cycle 13/26, 4/4 worlds complete. Clearance proposal is optional by admission and is correctly not invoked when fine succeeds. The nominal clearance/tube-hint generator is restricted to straight six-step two-group tasks; its failure is never a proof of infeasibility.

## Genuine new-candidate case: same historical narrow terminal task + V2 start actor
```bash
for mode in cheap cv base persistent_pre feedback; do
  python scripts/probe_managed_tube_pipeline.py \
    --source "$PREV/tube_refine" --family 0 --dynamic-family start \
    --ranking "$mode" --budget 45 --max-checks 64 \
    --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" \
    --factual-run "$BASE_RUN" --output "$R/hard_$mode"
done
```
The source must be the original `tube_refine/rows.json` with task records, not `refinement_review/rows.json`. The overlay is a constructed declared task, not a natural scene. All methods use the same proposal function, candidate bank and hard support; prediction is only used to rank candidate work, NOT to generate the controls or shrink support. Local Cheap/CV both 23 checks / 61 integrations, 4/4 complete; learned weights were unavailable locally. Root inference only; suffix execution is declared numerical and not a full rolling learned prediction experiment. Compare `ranking_work`, stage counters and `root_policy.json` as well as completion. The 45s budget is deliberately diagnostic; it is not an online real-time target. For a smaller budget run separately with a new output directory; UNKNOWN is a valid result.

## Regression
```bash
python -m pytest -q tests/test_phase7c_task_join.py tests/test_phase7c_pipeline_join.py tests/test_phase7c_task_value.py tests/test_phase7c_dynamic_management.py tests/test_phase7c_consolidation.py
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```
Upload summaries and root policies for hard_* and return_fine, server_audit.json, blockers.json, history_pair.json, task_dependency.json, and learning logs. Keep separate provenance for old and new evidence. Do not report simulation count as independent task count. No full-label regeneration or full joint training authorized by this runbook.
