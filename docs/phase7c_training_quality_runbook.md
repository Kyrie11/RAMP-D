# Phase7C Training Quality — server runbook

Base: exact uploaded First Training release (922 manifest entries). Keep the existing git worktree at `/home/senzeyu2/code/RAMP-D`. Review diff and commit/push locally, then pull on server. Do not overwrite previous reports, datasets, or checkpoints. No C++ rebuild is required for the experiments below; reuse the previously tested Native binary. If it has changed, validate its own build first.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
git pull --ff-only
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PREV="$ROOT/reports/phase7c_robust_bridge"
LAST="$ROOT/reports/phase7c_first_training"
R="$ROOT/reports/phase7c_training_quality"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_first_training
OLD_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_consolidation
RW_GROUPS=/data0/senzeyu2/dataset/RAMP-D/phase7c_dynamic_management/roadwork_video_groups
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
mkdir -p "$R"
```

## 1. P1/P3: first, reuse the actual task/checkpoint records

```bash
python scripts/audit_first_training_quality.py --source "$LAST" --output "$R/quality"
python scripts/probe_slab_reuse.py --source "$LAST/hard_cheap" --repeats 3 --output "$R/slab_reuse.json"
python scripts/probe_managed_tube_pipeline.py --source "$PREV/tube_refine" --family 0 --dynamic-family start --ranking base --factual-run "$LAST/factual_17" --budget 45 --max-checks 64 --memoize-slabs --skip-baseline --output "$R/hard_new17"
```

`--skip-baseline` explicitly omits the repeated fixed-bank baseline; compare task digest and full support against `$LAST/hard_cheap/summary.json`. Do not report the old baseline as a new run. New Base loads only its own audited checkpoint. Do not attach old Persistent/Feedback/Adapter weights to it. Optional comparable end-to-end runs, same host, same task and model, toggling only the memo flag; repeat and alternate order if estimating runtime. Final independent verification is never memoized by this new feature.

```bash
python scripts/probe_managed_tube_pipeline.py --source "$PREV/tube_refine" --family 0 --dynamic-family start --ranking base --factual-run "$LAST/factual_17" --budget 45 --max-checks 64 --skip-baseline --output "$R/hard_new17_nomemo"
python scripts/probe_dynamic_history_value.py --temporal --output "$R/history_timing.json"
```

Expected mechanism signal: identical full certificate evidence in local paired replay, 4/4 declared worlds in the new base integration, no new authorization from the history score. A wall-clock overrun may change search outcome; do not treat it as a mathematical certificate discrepancy. The memo flag is still optional.

## 2. P2: paired Event/Observation, multihorizon response, ROADWork

```bash
python scripts/train_marked_coupling.py --source "$DATA/protocol_h8" --audit-receipt "$DATA/protocol_h8_audit/summary.json" --marked "$LAST/scoped/marked" --epochs 6 --output "$R/marked_coupling"
python scripts/export_paired_protocol_multihorizon.py --source "$DATA/protocol_h8" --audit-receipt "$DATA/protocol_h8_audit/summary.json" --output "$R/causal_multihorizon"
python scripts/export_grouped_roadwork_mechanisms.py --source "$OLD_DATA/roadwork_visual" --groups "$RW_GROUPS" --per-group 6 --output "$R/roadwork"
```

The protocol source and audit must be the exact files used by the original marked run. The local source reconstruction matched all three hashes; it did not recreate a new independent dataset. If a path is absent, locate the existing file rather than regenerate and bypass the binding. ROADWork uses the existing visual JSONL and grouped reference index, not new image inference. Verify those paths on the server. Templates are review-only: no metric footprint, actual legal effectivity, awareness or intervention label inferred from pixels. `quality/prefix_labels.jsonl` is a finite-class diagnostic, not general Viability or a production training tensor. `causal_multihorizon/pairs.jsonl` is evidence-only until multihorizon training and protocol targets are separately admitted. New coupling is also offline only.

## 3. Additional factual training only if needed

The three uploaded new factual runs are already trained; do not repeat them. If testing mode selection, keep the same accepted cache, architecture, selection and seed, change only `--mode-quality-weight` (e.g. 0.1 with temperature 0.2). This is an optional proposed ablation, not a locally run experiment. Check the actual existing training command in its report before changing any flags. Use a separate evaluation manifest with no training record overlap for both model generations before claiming that more data improved prediction on the same task. Do not replace the three existing checkpoints by validation score alone. Do not pass the new factual checkpoint to old lineage-bound Persistent/Feedback/Adapter without separate retraining and identity checks.

## 4. Regression

```bash
python -m pytest -q tests/test_phase7c_training_quality.py tests/test_phase7c_first_training.py tests/test_phase7c_task_join.py tests/test_phase7c_pipeline_join.py tests/test_phase7c_prediction_bridge.py tests/test_phase7c_task_value.py tests/test_phase7c_dynamic_management.py tests/test_phase7c_consolidation.py tests/test_phase7c_continuous_integration.py tests/test_phase7c_persistent_contract.py
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

Local targeted result: 62 passed in 24.16s (uploaded Native library, not fresh compilation). Full learning suite not rerun locally. Upload new reports, including summaries, hashes, root policy and `learning.log`; no need to regenerate old labels or upload the full raw dataset. P0 CARLA remains an independent workstream: obtain new held-out physical response/estimation/continuous intersample envelopes, recertify, then run multiple cycles. No new physical authorization in this release.
