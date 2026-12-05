# Reproduce Phase7C task execution
Use a new empty release folder. All outputs must be fresh; do not overwrite prior reports.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_task_execution
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_task_execution.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_task_execution"
PREV="$ROOT/reports/phase7c_state_search"
WORLD="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
FACTUAL="$ROOT/reports/local_radial_7"
mkdir "$R"
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/probe_multistage_velocity_planner.py --output "$R/velocity"
python scripts/audit_multistage_velocity_planner.py --source "$R/velocity" --output "$R/velocity_audit.json"
python scripts/probe_multistage_search_value.py --source "$R/velocity" --output "$R/search_value"
python scripts/audit_resource_sequence_evidence.py --carla "$PREV/carla_state" --sumo "$PREV/sumo_track" --output "$R/resource_sequence"
python scripts/audit_public_state_delivery.py --source "$PREV/carla_state" --output "$R/public_delivery"
python scripts/audit_carla_model_resource.py --source "$PREV/carla_state" --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --draws 16 --output "$R/carla_model"
python scripts/probe_logged_state_planner.py --source "$PREV/carla_state" --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --draws 8 --output "$R/logged_shadow"
python scripts/export_task_execution_review.py --velocity "$R/velocity" --audit "$R/velocity_audit.json" --search "$R/search_value" --sequence "$R/resource_sequence" --delivery "$R/public_delivery" --output "$R/review_index"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
PYTHONPATH=python python -m pytest -q tests/test_phase7c_task_execution.py tests/test_phase7c_state_search.py tests/test_phase7c_prediction_bridge.py tests/test_phase7c_resource_bridge.py tests/test_phase7c_resource_training.py tests/test_phase7c_continuous_integration.py tests/test_phase7c_typed_integration.py | tee "$R/targeted.log"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```

Expected scoped results: 4/4 numerical, 24 cycles, 16 nonzero jerk, 4 inherited, 48 full replay; delayed UNKNOWN; 276 pure passed/11 deselected and 40 targeted. Actual timing hardware dependent. Do not relax verification to reproduce expected counts.

## CARLA experimental conformance (not physical authorization)
Town06_Opt CARLA 0.9.16, empty, asynchronous, exclusive tick, no other clients or actors. Default shadow only; use separate fresh directories. Experimental actuator trial uses illustrative bounded speed servo and terminates on measured projected discrepancy; not a safety controller. Run only in isolated simulation. Preserve nonconformance receipts. Do not force continuation or use a real vehicle.

```bash
python scripts/probe_carla_planner_actuation.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_planner_shadow"
# Only if shadow source/context is valid, optionally run experimental simulation:
python scripts/probe_carla_planner_actuation.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --confirm-isolated-world --confirm-exclusive-tick --experimental-actuator --output "$R/carla_actuator_trial"
```

Return actual summary and trace, including cleanup errors and first mismatch. No new full data generation, no repeat of 2560 existing scoped tasks. Source review outputs are not training-authorized. Existing old server paths assumed per prior runbook; if missing, locate the original unchanged directory rather than relabel files. No paper changes.
