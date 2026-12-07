# Phase 7C First Training: server runbook

This release merges the user-supplied Pipeline Join (875 hashes) with the earlier Task Join interfaces, retains both histories, and adds a scoped training runner, offline finite-work ranker, exact-manifest indexed factual training and incremental review reuse. It is NOT a complete paper REA or production authorization. Do not replace original checkpoints until task-level selection and independent holdout pass. No need to repeat V2 or regenerate existing 3000-scene geometry/response labels.

## 1. Deployment

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
git pull --ff-only
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PREV="$ROOT/reports/phase7c_robust_bridge"
LAST="$ROOT/reports/phase7c_pipeline_join"
export R="$ROOT/reports/phase7c_first_training"
export DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_first_training
mkdir -p "$R" "$DATA"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
BASE_CACHE="$ROOT/reports/factual_500_freshdev"
BASE_RUN="$ROOT/reports/local_radial_7"
PERSISTENT_RUN="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK_RUN="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
OLD_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_consolidation
CLOSED_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_closed_loop
EXPANDED="$CLOSED_DATA/derived_2000_1000"
EM="$CLOSED_DATA/manifest_2000_1000.json"
RECOVERED=/data0/senzeyu2/dataset/RAMP-D/phase7c_task_readiness/mapfree_rejected
SCENARIO=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
```

All paths follow previous server commands, verify existence. Run from repository root. Keep output directories distinct; programs reject existing partial directories. Reuse original checkpoints for paired planner comparisons.

## 2. Reuse existing factual supervision and train first declared-domain loss bundle

```bash
python scripts/audit_consolidated_index.py --index "$OLD_DATA/label_index" --geometry "$EXPANDED" --recovery "$RECOVERED" --output "$R/index_audit.json"
python scripts/audit_factual_checkpoint.py --cache "$BASE_CACHE" --run "$BASE_RUN" --output "$R/base_checkpoint_audit.json"
# Full declared protocol grid (432 runs, 48,384 rows, horizon=8 ticks),
# independent source replay once, marked/world/task training and eight losses.
# Optional PROTOCOL_SOURCE, PROTOCOL_AUDIT, CURVED_SOURCE may point at exact
# previously generated artifacts with matching identity.
DATA="$DATA" R="$R/scoped" bash scripts/run_phase7c_first_training.sh
```

Expected: 32,256 training / 16,128 validation protocol rows; 144 / 72 matched initial intervention pairs; 162 fixed curved candidate rows. This is separate source-typed model training, not full 2D joint REA. The eight-loss optimizer updates 8 minibatches as a routing acceptance test, NOT convergence. Keep pretrained separate branches; joint candidate is not promoted. Event/Observation direct heads are separate marginals, not a coherent joint event-observation distribution. Causal loss is a marginal longitudinal response difference, not complete exogenous-event invariance.

## 3. Factual full current audited roster and baseline training

Existing `BASE_CACHE` already supports independent factual training. To reproduce baseline architecture with original data:

```bash
python scripts/train_factual.py --cache "$BASE_CACHE" --output "$R/factual_baseline_7" --epochs 10 --batch-size 2 --seed 7 --hidden 64 --modes 3 --neighbors 16 --motion-context --local-history --objective radial_laplace --selection nll --indexed-cache
```

This is an independent candidate, not a recreation of the original exact training schedule; use the original report's settings for exact reproduction. For 2,000/1,000 raw roster, generate only the **new feature representation**, not existing resource labels. Strict geometry rejections are recorded; mapfree start/speed supervision remains separate. The command below uses explicit development settings (30 future ticks, 11 history ticks, 128 actors, 256 map tokens); to match original settings read `$BASE_CACHE/summary.json` and choose accordingly. Model adapters bound to the original checkpoint cannot be silently reused with the new base.

```bash
python scripts/prepare_factual_dataset.py --scenario-root "$SCENARIO" --manifest "$EM" --strict-geometry --horizon 30 --history-steps 11 --max-agents 128 --max-map 256 --closest-map-crop --output "$DATA/factual_2000_1000"
for seed in 7 17 27; do
  python scripts/train_factual.py --cache "$DATA/factual_2000_1000" --output "$R/factual_${seed}" --epochs 10 --batch-size 2 --seed "$seed" --hidden 64 --modes 3 --neighbors 16 --motion-context --local-history --objective radial_laplace --selection nll --indexed-cache || break
done
python scripts/audit_factual_checkpoint.py --cache "$DATA/factual_2000_1000" --run "$R/factual_7" --output "$R/factual_7_audit.json"
```

Indexed-cache keeps rows on disk, validates file/row hashes and identity. No claim of a runtime speedup; use fast local storage and sufficient disk space. Raw dataset not present in assistant environment. This roster remains development data, not independent final test. Do not combine official test/future inputs or refresh validation repeatedly to optimize reported scores.

## 4. Optional scale-out of existing derived factual/occupancy review, no duplicate generation

2,000+1,000 scene labels are already fully accounted for. Only if additional coverage is needed, extend training to a chosen audited size (example 10,000; not entire WOMD) without changing validation. This path is source-bound and does not grant full label training permission. Delta-only exporter verifies prior receipt/identity and skips all already accounted scenes. Keep the original recovery/index. No unified multi-shard training loader for these review references yet.

```bash
python scripts/extend_phase7c_manifest.py --base-manifest "$EM" --train-limit 10000 --max-shards 100 --output "$DATA/manifest_10000_1000.json"
python scripts/export_derived_supervision.py --manifest "$DATA/manifest_10000_1000.json" --all-raw --queue-context --raw-split training --reuse-reviewed-manifest "$EM" --reuse-reviewed-source "$EXPANDED" --output "$DATA/derived_delta"
python scripts/replay_derived_sample.py --source "$DATA/derived_delta" --manifest "$DATA/manifest_10000_1000.json" --reuse-reviewed-manifest "$EM" --reuse-reviewed-source "$EXPANDED" --samples 30 --check-direct-geometry --output "$R/derived_delta_replay.json"
python scripts/recover_mapfree_factual.py --source "$DATA/derived_delta" --manifest "$DATA/manifest_10000_1000.json" --output "$DATA/mapfree_delta"
python scripts/build_phase7c_label_index.py --geometry "$DATA/derived_delta" --recovery "$DATA/mapfree_delta" --output "$DATA/index_delta"
```

Do not call split-based classifier diagnostics on a train-only delta as if it had validation. The old validation remains fixed. If using shard partitions, keep distinct outputs and check union of all requested/accepted/rejected receipts. Do not regenerate old geometry or mapfree data. Raw new delta route not executed locally; tests cover identity/reuse and indexed cache, not whole WOMD. Full official dataset sweep is not yet authorized, and no missing Event/Causal/Deadline labels are fabricated.

## 5. SC finite-work pilot and actual hard task integration

```bash
python scripts/train_sc_work_pilot.py --source "$LAST/dynamic_v2_12" --output "$R/sc_work" --heldout slow
for mode in cheap cv base persistent_pre feedback; do
  python scripts/probe_managed_tube_pipeline.py --source "$PREV/tube_refine" --family 0 --dynamic-family start --ranking "$mode" --budget 45 --max-checks 64 --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" --factual-run "$BASE_RUN" --output "$R/hard_$mode" || break
done
python scripts/probe_managed_tube_pipeline.py --source "$PREV/tube_refine" --family 0 --dynamic-family start --ranking sc_work --sc-work-run "$R/sc_work" --budget 45 --max-checks 64 --output "$R/hard_sc_work"
python scripts/probe_resource_clearance_join.py --source "$LAST/dynamic_v2_12" --budget 45 --max-checks 64 --output "$R/return_fine"
python scripts/probe_dynamic_history_value.py --output "$R/history_pair.json"
python scripts/probe_anytime_acceptance.py --output "$R/anytime_acceptance.json"
```

SC is rank-only for `verify` actions, not a trained cross-stage selector of fine/forecast/expand yet. No online learning or support pruning. The hard overlay uses the start mechanism seen in SC training, so it is an integration check, not heldout generalization. The finite work pilot has no evidence of improvement over Cheap. A failed or UNKNOWN proposed path is not a proof of general infeasibility. Full real-time behavior is not certified.

## 6. Regression and upload

```bash
python -m pytest -q tests/test_phase7c_first_training.py tests/test_learning_pilot.py tests/test_phase7c_pipeline_join.py tests/test_phase7c_task_join.py tests/test_phase7c_task_value.py tests/test_phase7c_task_readiness.py
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

Upload reports (not full raw dataset), checkpoint reports, new task root receipts and source manifest/summary hashes. `scoped` report and candidate checkpoints, `hard_*`, `return_fine`, `history_pair.json`, and `learning` are most important. For subsequent actual full REA, need paired response logs, observer-specific protocol/receipt records, independent families with fine/expansion/unresolved action outcomes, task-specific continuous CCG route mappings, and L3 tracking contract. No new CARLA command is needed in this release; use previous L3 runbook to collect expanded held-out sequences in parallel.
