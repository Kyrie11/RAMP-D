# Phase7C Prediction Planner — server reproduction

Use a fresh release directory. All experiments are scoped; no formal SC/online authorization. The 2560-family dataset is reused, not regenerated. Original model weights and WOMD cache stay on the server.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_prediction_planner
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_prediction_planner.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_prediction_planner"
PREV="$ROOT/reports/phase7c_resource_bridge"
DATA=/data0/senzeyu2/dataset/RAMP-D/final/scoped_resource_grid_v1
WORLD="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
FACTUAL="$ROOT/reports/local_radial_7"
C="$ROOT/reports/phase7bc_relation/factual_external"
ORIGINAL_CACHE="$ROOT/reports/factual_500_freshdev"
SEM="$ROOT/reports/phase7c_typed_integration/carla_semantic_teacher"
mkdir "$R"
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/probe_prediction_resource_planner.py --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --draws 8 --budget 6 --output "$R/prediction"
python scripts/audit_prediction_resource_planner.py --source "$R/prediction" --output "$R/prediction_audit.json"
python scripts/probe_prediction_resource_planner.py --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --draws 8 --budget 6 --max-scored-paths 2 --root-only --output "$R/prediction_limited"
python scripts/audit_prediction_resource_planner.py --source "$R/prediction_limited" --output "$R/prediction_limited_audit.json"
python scripts/probe_planner_work.py --output "$R/planner_work.json"
python scripts/probe_public_multiple_shooting.py --maxiter 20 --output "$R/shooting"
python scripts/train_scoped_resource_distribution.py --source "$DATA" --epochs 25 --batch 128 --output "$R/scoped_training"
python scripts/audit_paired_resource_receipt.py --source "$PREV/real_resource50" --output "$R/paired_resource.json"
python scripts/audit_real_resource_joint.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL" --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --seed 7 --limit 10 --draws 32 --output "$R/real_partial10"
[ -f "$SEM/summary.json" ] || SEM="$NEW/docs/evidence/phase7c_resource_training/server_receipts/carla_semantic_teacher"
python scripts/audit_lidar_cluster_proposals.py --source "$SEM" --output "$R/cluster_proposals"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
PYTHONPATH=python python -m pytest -q tests/test_phase7c_prediction_bridge.py tests/test_phase7c_resource_bridge.py tests/test_phase7c_resource_training.py tests/test_phase7c_continuous_integration.py tests/test_phase7c_typed_integration.py | tee "$R/targeted.log"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```

Only after inspecting `real_partial10` run the identical real-resource command with `--limit 50 --draws 128 --output "$R/real_partial50"` instead. These are reused development scenes, not a fresh independent test. No automatic production grant. Return summary and actor/partial_actor rows for review.

Optional live CARLA: on an isolated, empty Town06_Opt asynchronous world with exclusive tick control:

```bash
python scripts/probe_carla_semantic_visibility.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --steps 8 --paired-raw --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_paired_raw"
```

This is a static measurement/proposal smoke, not a live vehicle-driving experiment. Keep original raw and semantic files, summary and cleanup status. A missing measurement never grants support removal. No new full-dataset generation. Return the reports and training checkpoint hashes; no need to resend the 2560 task rows. The previous full data is only scoped synthetic pretraining, not general continuous deferral.
