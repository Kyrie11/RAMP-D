# Phase 7C Task Readiness — server runbook

Use your existing local checkout to overlay this release, inspect git diff, commit/push, then git pull on server. Do not overwrite reports or data. The release manifest describes the delivered source tree, not arbitrary local edits. Do not regenerate it to hide mismatches.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
git pull --ff-only
python scripts/verify_release.py
git rev-parse HEAD
export PYTHONPATH="$ROOT/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PREV="$ROOT/reports/phase7c_robust_bridge"
CLOSED="$ROOT/reports/phase7c_closed_loop"
R="$ROOT/reports/phase7c_task_readiness"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_task_readiness
mkdir -p "$R" "$DATA"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
test -f "$RAMPD_INTERVAL_LIB"
BASE_CACHE=reports/factual_500_freshdev
BASE_RUN=reports/local_radial_7
OLD_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_execution_readiness
STALE_MANIFEST="$OLD_DATA/stale_manifest.json"
DERIVED="$OLD_DATA/derived_review"
DERIVED_MANIFEST="$OLD_DATA/stale_manifest.json"
# Adjust CLOSED_DATA to the actual previous $DATA, if different.
CLOSED_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_closed_loop
EXPANDED="$CLOSED_DATA/derived_2000_1000"
EM="$CLOSED_DATA/manifest_2000_1000.json"
python scripts/audit_phase7c_inputs.py --base-cache "$BASE_CACHE" --base-run "$BASE_RUN" --stale-manifest "$STALE_MANIFEST" --derived "$DERIVED" --derived-manifest "$DERIVED_MANIFEST" --stale-result "$CLOSED/stale_physics_7/summary.json" --output "$R/input_identity.json"
```

If input check fails, stop and preserve the report; do not change the digest to force PASS. These are exact identities, not proof of log-family isolation.

## P2 — reuse existing labels, restore map-independent candidates only

```bash
python scripts/audit_derived_review.py --source "$EXPANDED" --output "$R/derived_reaudit.json"
python scripts/recover_mapfree_factual.py --source "$EXPANDED" --manifest "$EM" --output "$DATA/mapfree_rejected"
# Optional independent direct polygon check; also rechecks rejection roster, may be slow.
python scripts/replay_derived_sample.py --source "$EXPANDED" --manifest "$EM" --samples 30 --check-direct-geometry --output "$R/direct_geometry_replay.json"
```

Expected accepted/rejected 1727/1273 for the uploaded summary; map-free recovery counts unknown until raw records are read. The map-free artifact only produces ordinary sampled start/speed-drop review rows, not Joint tensors, not map geometry, not formal causal labels. No merging old/new overlaps by concatenation, no automatic training authorization. Do not regenerate existing 1727 labels. Old output directories are immutable. Use exact source identity, scenario split, cutoff and target semantics for future merge/dedup; keep old dev set isolated.

## P3 — constraint stress matrix and inheritance

```bash
python scripts/probe_task_family_matrix.py --output "$R/task_matrix"
python scripts/probe_inherited_execution.py --output "$R/inherited_execution.json"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

The matrix uses the same physical finite table only for receipt-delay variants, and never substitutes a projected table for final online certification. Expected 4 physical families, 16 public variants. Local old Native library result: reference 2/4, Cheap 2/4; 4/16 public variants have a discoverable finite strategy. UNKNOWN is not infeasibility. Timings depend on machine. New profile fields separate candidate verification, integration, final replay, preparation, ranking and synthesis. Current implementation has soft deadlines only. No need to repeat prior 0/0.1/1/5/20 s benchmark unless profiling a changed scheduler.

## P1 — task-level public history bridge

The prior `probe_integrated_state_cycle.py` source/weights are required, not included in the latest upload. Use the exact same source and persistent/feedback/factual runs as the previous integrated probe. For example after binding the actual paths:

```bash
python scripts/probe_integrated_state_cycle.py --source "$STATE_SOURCE" --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" --factual-run "$BASE_RUN" --prefer-inherited --output "$R/integrated_history"
```

Use a fresh output directory. This integrates a sampled-contact registry into the declared public packet probe only; not real perception, not an update of the hard world support, not trained REA integration. Missing current observation stays unknown. No future/source-time leakage is permitted. If the prior source/run paths are unknown, upload the prior integrated probe command and state_logs.json, checkpoint reports and weights rather than generating unrelated replacements.

## P0 — parallel CARLA

Existing nine calibration traces are already sufficient for repeating the present diagnostic. Do not rerun the same 36 samples as evidence of a global bound. Preserve original `DIST`. Next experiment requires new initial speeds/command histories, independent holdout, and a separate sample/continuous tracking-error contract. Do not launch a real vehicle or interpret a successful proxy certificate as physical authorization. No new CARLA calibration was run here. Existing script still accepts `--calibration-profile hold|rise|fall`, using the previous isolated-world runbook. Further L3 multi-cycle design is pending identification evidence. L4 scenario visualization should synchronize actual rule changes, public receipt, support, plan/certificate IDs and measured execution.

## Return

Upload input_identity.json, mapfree_rejected/summary.json (sampled rows if large), direct_geometry_replay.json if run, task_matrix, inherited_execution.json, learning logs, integrated_history if prerequisites available. For complete task-level training also provide original integrated state log and persistent/feedback/factual weight reports, and the ROADWork raw annotation subset or its exact path/schema. No repeat upload of paper or old immutable label files needed.
