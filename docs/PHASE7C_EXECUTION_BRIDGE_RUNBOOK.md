# Execution bridge: server reproduction
Run in a fresh directory. No physical authorization, no new full production grant. All CARLA runs are isolated research experiments only. Source paths match the previously used report locations; inspect `test -f` before running. Commands assume shell variables below in one Bash session.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_execution_bridge
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_execution_bridge.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_execution_bridge"
PREV="$ROOT/reports/phase7c_actuator_contract"
mkdir "$R"
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/probe_actuator_identification.py --source "$PREV/carla_physics" --output "$R/identification.json"
python scripts/probe_public_resource_support.py --source "$PREV/carla_physics" --output "$R/public_resource_support.json"
python scripts/audit_dynamic_mechanism_coverage.py --source "$PREV/carla_physics" --geometry-audit "$PREV/carla_physics_audit.json" --output "$R/physical_coverage.json"
python scripts/audit_world_resource_paths.py --source "$PREV/carla_model" --output "$R/carla_joint.json"
python scripts/audit_world_resource_paths.py --source "$PREV/sumo_new_paths" --output "$R/sumo_joint.json"
python scripts/probe_continuous_public_control.py --output "$R/control_proposals"
python scripts/probe_search_task_diversity.py --output "$R/search_diversity"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
PYTHONPATH=python python -m pytest -q tests/test_phase7c_execution_bridge.py tests/test_phase7c_actuator_contract.py tests/test_phase7c_task_execution.py tests/test_phase7c_state_search.py tests/test_phase7c_prediction_bridge.py tests/test_phase7c_resource_bridge.py tests/test_phase7c_resource_training.py tests/test_phase7c_continuous_integration.py tests/test_phase7c_typed_integration.py | tee "$R/targeted.log"
```

## CARLA 0.9.16 (new, not locally run)
Start Town06_Opt in an empty isolated asynchronous world. Do not run several ticking clients concurrently. `--ackermann-matrix` is a desired-state controller experiment, not direct jerk actuation. Read back actual gear and wheel angle. Physical reverse coverage must actually occur; not guaranteed by the arm name.

```bash
python scripts/probe_carla_state_resource.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --steps 220 --extended --calibration-matrix --ackermann-matrix --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_physics"
python scripts/audit_carla_state_resource.py --source "$R/carla_physics" --output "$R/carla_physics_audit.json"
python scripts/audit_dynamic_mechanism_coverage.py --source "$R/carla_physics" --geometry-audit "$R/carla_physics_audit.json" --output "$R/carla_coverage.json"
python scripts/audit_actuator_transition_matrix.py --source "$R/carla_physics" --output "$R/carla_matrix"
python scripts/probe_carla_planner_actuation.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --confirm-isolated-world --confirm-exclusive-tick --output "$R/live_shadow"
```

Optional isolated experimental Ackermann reference tracking (not authorized, abort on first measured proxy nonconformance):
```bash
python scripts/probe_carla_planner_actuation.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --confirm-isolated-world --confirm-exclusive-tick --experimental-ackermann --output "$R/ackermann_trial"
```
Do not treat this as a complete CARLA safety test. The old straight proxy remains; measured yaw, wheel-angle and reference-point kinematics still require a valid model.

Return raw `state_logs.json`, `summary.json`, geometry/coverage/matrix reports, and `trace.json` from actual shadow and optional Ackermann experiment. Also return `search_diversity`, `control_proposals`, learning/native logs. Preserve all nonconformance and UNKNOWN. Do not generate new continuous labels under `final/`.
