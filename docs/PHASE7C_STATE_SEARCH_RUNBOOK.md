# Phase7C State Search — server reproduction

Use a fresh directory, do not modify manifest or convert line endings. All outputs must be new directories/files. The experiments are scoped diagnostics, not road-use authorization.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_state_search
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_state_search.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_state_search"
PREV="$ROOT/reports/phase7c_prediction_planner"
WORLD="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
FACTUAL="$ROOT/reports/local_radial_7"
DATA=/data0/senzeyu2/dataset/RAMP-D/final/scoped_resource_grid_v1
SUMO="$ROOT/reports/phase7c_persistent_worlds"
mkdir "$R"
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/audit_partial_resource_receipt.py --source "$PREV/real_partial50" --output "$R/partial.json"
python scripts/audit_paired_lidar_raw.py --source "$PREV/carla_paired_raw" --output "$R/lidar.json"
python scripts/probe_prediction_resource_planner.py --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --draws 8 --budget 6 --max-scored-paths 2 --include-cheap --output "$R/prediction"
python scripts/audit_prediction_resource_planner.py --source "$R/prediction" --output "$R/prediction_audit.json"
python scripts/probe_search_value.py --train 12 --validation 12 --stratified --seed-base 83101 --output "$R/search_value"
python scripts/probe_full_state_shooting.py --maxiter 15 --limit 2 --output "$R/shooting"
python scripts/probe_resource_boundary_transfer.py --source "$DATA" --epochs 15 --output "$R/boundary"
python scripts/audit_sumo_track_resource.py --source "$SUMO"/sumo_gap_* --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --draws 16 --output "$R/sumo_track"
```

CARLA 0.9.16, Town06_Opt, empty isolated asynchronous world, exclusive ticking client. Actual actuation smoke below is on simulator-owned target only, ego static, no planner control. Do not use simulator ground truth as a public perception claim. Scripted alternative is geometry-only, not physical validation.

```bash
python scripts/probe_carla_state_resource.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --steps 100 --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_state"
python scripts/audit_carla_state_resource.py --source "$R/carla_state" --output "$R/carla_state_audit.json"
```

Regression:

```bash
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
PYTHONPATH=python python -m pytest -q tests/test_phase7c_state_search.py tests/test_phase7c_prediction_bridge.py tests/test_phase7c_resource_bridge.py tests/test_phase7c_resource_training.py tests/test_phase7c_continuous_integration.py tests/test_phase7c_typed_integration.py | tee "$R/targeted.log"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```

Return summary, rows, certificate audit and raw CARLA receipts (not all historical 2560 rows). Do not expand label production. Local evidence is under docs/evidence/phase7c_state_search. Original weights not changed. Some historical directories may vary: use actual matching source, not an arbitrary replacement. Latest state adapter requires exact cutoff and validates sample tube membership; prior local full prediction run precedes these final checks, so server rerun required.
