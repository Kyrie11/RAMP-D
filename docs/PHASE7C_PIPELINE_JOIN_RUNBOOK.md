# Phase 7C Pipeline Join server runbook

Update locally by overlaying this complete ZIP on the git worktree and reviewing the diff; commit/push, then pull on the server. Do not use the older dynamic_management zip. Do not change MANIFEST.sha256 manually.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
git pull --ff-only
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PREV="$ROOT/reports/phase7c_robust_bridge"
CLOSED="$ROOT/reports/phase7c_closed_loop"
R="$ROOT/reports/phase7c_pipeline_join"
mkdir -p "$R"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
```

## 1. New integrated mechanism (no learned checkpoints needed)

```bash
python scripts/probe_managed_tube_pipeline.py --source "$PREV/tube_refine" --output "$R/managed_hard" --budget 30 --max-checks 64
python scripts/probe_task_dependency.py --output "$R/task_dependency.json"
python -m pytest -q tests/test_phase7c_pipeline_join.py tests/test_phase7c_task_value.py tests/test_phase7c_dynamic_management.py tests/test_phase7c_closed_loop.py tests/test_phase7c_execution_readiness.py tests/test_phase7c_robust_bridge.py
```

Expected mechanism: fine original bank UNKNOWN, new candidate certified and committed, four declared branches complete, no new checks/integrations after root. Time is machine-dependent and not hard realtime. For a negative budget control use a separate output dir, `--budget 0.1`; do not expect certification.

## 2. Missing previous server V2 runs, highest priority for learned model decisions

```bash
PERSISTENT_RUN="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK_RUN="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
BASE_RUN="$ROOT/reports/local_radial_7"
ADAPTER="$CLOSED/stale_physics_7"
common=(--prefix-v2 --gated --cheap-checks 4 --stop-impossible --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" --factual-run "$BASE_RUN" --stale-adapter-run "$ADAPTER")
for n in 12 24; do
  b=10; if [ "$n" = 24 ]; then b=20; fi
  python scripts/probe_dynamic_task_value.py "${common[@]}" --budget "$b" --max-checks "$n" --output "$R/dynamic_v2_$n" || break
  python scripts/audit_dynamic_online_value.py --source "$R/dynamic_v2_$n" --output "$R/dynamic_v2_${n}_audit.json" || break
done
```

The V2 fixed bank is a mechanism diagnostic; it does not yet test learned choice of a new continuous proposal. Do not conflate V1 with V2 or claim new server results from the old reports.

## 3. Existing supervision, no regeneration

```bash
OLD_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_consolidation
EXPANDED=/data0/senzeyu2/dataset/RAMP-D/phase7c_closed_loop/derived_2000_1000
RECOVERED=/data0/senzeyu2/dataset/RAMP-D/phase7c_task_readiness/mapfree_rejected
python scripts/train_indexed_start_diagnostic.py --index "$OLD_DATA/label_index" --geometry "$EXPANDED" --recovery "$RECOVERED" --output "$R/start_partial.json"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

Upload the new report folder (not old phase7c_dynamic_management), plus commit hash and integrity log. Existing V2 reports if already produced can be uploaded without rerunning. No need to upload full data or unchanged paper. For full dynamic REA training the checkpoint files and previous protocol intervention summaries will be needed; no need to change the existing paths or regenerate the 3000-scenario labels.
