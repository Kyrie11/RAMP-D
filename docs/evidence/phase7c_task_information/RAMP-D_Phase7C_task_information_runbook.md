# Phase 7C — Task Information Bridge: server runbook

Use the existing Git workflow, do not overwrite trained weights or existing report directories. The package preserves all Training Quality interfaces. No raw WOMD, real CARLA or new native build was available for this development run. All optional prediction variants are non-authorizing.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
git pull --ff-only
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PREV="$ROOT/reports/phase7c_robust_bridge"
FIRST="$ROOT/reports/phase7c_first_training"
LAST="$ROOT/reports/phase7c_training_quality"
R="$ROOT/reports/phase7c_task_information"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_first_training
OLD_CACHE="$ROOT/reports/factual_500_freshdev"
NEW_CACHE="$DATA/factual_2000_1000"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
mkdir -p "$R"
```

## 1. New task-information and proposal diagnostics

```bash
python scripts/audit_protocol_task_information.py --source "$DATA/protocol_h8" --audit-receipt "$DATA/protocol_h8_audit/summary.json" --marked "$FIRST/scoped/marked" --coupling "$LAST/marked_coupling" --output "$R/protocol_task_information"
python scripts/audit_protocol_lifecycle_reuse.py --source "$DATA/protocol_h8" --audit-receipt "$DATA/protocol_h8_audit/summary.json" --output "$R/lifecycle"
python scripts/train_prefix_viability_pilot.py --source "$FIRST/scoped/task" --output "$R/prefix_viability"
python scripts/probe_managed_tube_pipeline.py --source "$PREV/tube_refine" --family 0 --dynamic-family start --ranking base --factual-run "$FIRST/factual_17" --budget 45 --max-checks 64 --memoize-slabs --skip-baseline --task-proposal --output "$R/hard_proposal"
```

These do not regenerate the original protocol dataset. The first script uses the entire declared path grid with the same public prefix and fixed ego query, not a generated online support or new causal interventions. The proposal experiment uses short nominal occupancy profiles frozen under original proposals. Expected local mechanism results: 7764 groups; 1584 mixed-window groups; no order changes among those groups; 4/4 declared worlds with 23 checks and 61 integrations in hard_proposal; no selected learned variant in the local run. The proposal is optional. Compare `selected_variant_worlds`, `proposal_receipts`, `root_policy.json`, and actual work rather than proxy loss. Never infer physical authorization. Use distinct output dirs for repeats.

## 2. Common holdout (no fitting)

```bash
python scripts/evaluate_common_factual.py \
 --original-cache "$OLD_CACHE" --run "$ROOT/reports/local_radial_7" \
 --original-cache "$NEW_CACHE" --run "$FIRST/factual_7" \
 --original-cache "$NEW_CACHE" --run "$FIRST/factual_17" \
 --original-cache "$NEW_CACHE" --run "$FIRST/factual_27" \
 --exclude-manifest /data0/senzeyu2/dataset/RAMP-D/phase7c_closed_loop/manifest_2000_1000.json \
 --exclude-manifest "$DATA/manifest_10000_1000.json" \
 --limit 300 --max-shards 40 --output "$R/common_factual"
```

Add earlier used manifests via repeated `--exclude-manifest` (including any previously inspected validation records). The exact path for old cache/run is from your provided configuration; the script verifies bindings and refuses mismatched feature settings, source roots, identities or cache hashes. If an extra manifest does not exist, identify its actual location; do not omit a known-used dataset to force evaluation. `manifest.json` contains a legacy training schema sentinel which is never streamed, and cannot be used by `prepare` for a training cache. Evaluation uses strict geometry admission, so 300 requested is not 300 guaranteed accepted. Exact record isolation is not recording-family or map isolation. Preserve the common set as final evaluation; do not choose tuning parameters on it. If comparing new auxiliaries on the common set, choose them on existing dev data first and include them in one frozen evaluation (or keep a separate final holdout). This evaluates factual logged ego query; not counterfactual response.

## 3. Small auxiliary ablation (existing new cache, no new raw labels)

```bash
for variant in mode mode_event; do
  extra=(--mode-quality-weight 0.1 --mode-quality-temperature 0.2)
  if [ "$variant" = mode_event ]; then extra+=(--weak-event-weight 0.1 --weak-event-relevance 1.0); fi
  python scripts/train_factual.py --cache "$NEW_CACHE" --output "$R/factual_17_${variant}" \
    --epochs 10 --batch-size 2 --seed 17 --hidden 64 --modes 3 --neighbors 16 \
    --motion-context --local-history --objective radial_laplace --selection nll --indexed-cache \
    "${extra[@]}" || break
  python scripts/audit_factual_checkpoint.py --cache "$NEW_CACHE" --run "$R/factual_17_${variant}" --output "$R/factual_17_${variant}_audit.json" || break
done
```

Compare with `$FIRST/factual_17` on the same existing validation set first. Proxy event loss uses complete, known factual future only, not causal or certified critical-resource labels; detached proximity weight uses public CV and explicit ego query. No new persistent/feedback binding to the new checkpoints. No default promotion without event recall/calibration and task-level evidence. Use common test only after fixing model selection. The local test only verifies gradients and synthetic training wiring; raw WOMD tuning was not performed here.

## 4. Regression

```bash
python -m pytest -q tests/test_phase7c_task_information.py tests/test_phase7c_training_quality.py tests/test_phase7c_first_training.py tests/test_phase7c_task_join.py tests/test_phase7c_pipeline_join.py tests/test_phase7c_prediction_bridge.py tests/test_phase7c_task_value.py tests/test_phase7c_dynamic_management.py tests/test_learning_pilot.py
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

Upload the new summary JSONs, common evaluation manifest and per-scene metrics, auxiliary reports and weights, root policy, and learning logs. Full CARLA execution remains an independent track; do not alter physical bounds based on these experiments.
