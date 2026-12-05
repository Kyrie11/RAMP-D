# Server reproduction — isolated simulation only

Unpack into new directory, use bash and mfrp. Do not override the previous release. The full set of core commands is also in the chat reply. Check actual results, not expected labels alone.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_actuator_contract
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_actuator_contract.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_actuator_contract"
PREV="$ROOT/reports/phase7c_task_execution"
STATE="$ROOT/reports/phase7c_state_search/carla_state"
WORLD="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
FACTUAL="$ROOT/reports/local_radial_7"
SUMO="$ROOT/reports/phase7c_persistent_worlds"
mkdir "$R"
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/audit_actuator_conformance.py --source "$PREV/carla_actuator_trial" --output "$R/actuator_audit.json"
python scripts/audit_velocity_resource_tubes.py --source "$PREV/velocity" --output "$R/polygon_audit.json"
python scripts/probe_velocity_amplitude.py --output "$R/amplitude"
python scripts/probe_multistage_search_value.py --source "$PREV/velocity" --output "$R/search"
python scripts/audit_public_state_delivery.py --source "$STATE" --output "$R/public_registry"
python scripts/probe_integrated_state_cycle.py --source "$STATE" --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --output "$R/integrated"
python scripts/audit_integrated_state_cycle.py --source "$R/integrated" --output "$R/integrated_audit.json"
python scripts/audit_world_resource_paths.py --source "$PREV/carla_model" --output "$R/old_carla_paths.json"
python scripts/audit_sumo_track_resource.py --source "$SUMO"/sumo_gap_* --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --draws 16 --output "$R/sumo_paths"
python scripts/audit_world_resource_paths.py --source "$R/sumo_paths" --output "$R/sumo_paths_audit.json"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
PYTHONPATH=python python -m pytest -q tests/test_phase7c_actuator_contract.py tests/test_phase7c_task_execution.py tests/test_phase7c_state_search.py tests/test_phase7c_prediction_bridge.py tests/test_phase7c_resource_bridge.py tests/test_phase7c_resource_training.py tests/test_phase7c_continuous_integration.py tests/test_phase7c_typed_integration.py | tee "$R/targeted.log"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```

CARLA Town06_Opt 0.9.16: empty isolated asynchronous world, exclusive ticking client, one experiment at a time. Do NOT execute learned live mode (shadow only); do not widen existing tube after nonconformance. Physical trial captures actual state only; geometry scripted trial separate. Preserve noncoverage and failure results.

```bash
python scripts/probe_carla_state_resource.py --expected-map Town06_Opt --steps 120 --extended --calibration-matrix --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_physics"
python scripts/audit_actuator_transition_matrix.py --source "$R/carla_physics" --output "$R/carla_matrix"
python scripts/audit_carla_state_resource.py --source "$R/carla_physics" --output "$R/carla_physics_audit.json"
python scripts/probe_carla_state_resource.py --expected-map Town06_Opt --steps 120 --extended --scripted --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_geometry"
python scripts/audit_carla_state_resource.py --source "$R/carla_geometry" --output "$R/carla_geometry_audit.json"
python scripts/audit_carla_model_resource.py --source "$R/carla_physics" --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --draws 16 --output "$R/carla_model"
python scripts/audit_world_resource_paths.py --source "$R/carla_model" --output "$R/carla_model_audit.json"
python scripts/probe_carla_planner_actuation.py --expected-map Town06_Opt --predict-mode feedback --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_live_shadow"
```

Optional second site selection: add --prefer-longest to physical matrix; check site identity, do not count duplicate as independent. Optional fresh headless SUMO queue matrix (not a turning/reversing test):

```bash
mkdir "$R/sumo_new"
for seed in 101 103 107; do
  for gap in 3.5 6.5 9.5; do
    python scripts/probe_sumo_queue_intervention.py --seed "$seed" --net-gap "$gap" --steps 120 --settle-steps 20 --delay 15 --extra 20 --output "$R/sumo_new/gap_${gap}_${seed}"
  done
done
python scripts/audit_sumo_pair_evidence.py --source "$R/sumo_new"/gap_* --output "$R/sumo_new_audit"
python scripts/audit_sumo_track_resource.py --source "$R/sumo_new"/gap_* --persistent-run "$WORLD" --feedback-run "$FEEDBACK" --factual-run "$FACTUAL" --draws 16 --output "$R/sumo_new_paths"
python scripts/audit_world_resource_paths.py --source "$R/sumo_new_paths" --output "$R/sumo_new_paths_audit.json"
```

Return raw state_logs.json, summary.json, matrix rows, audit outputs, integrated summary and episodes, calibration/geometry coverage and Native regression. No new full production approval. Keep final/scoped_resource_grid_v1 unchanged. Do not repeat failed experimental actuator command until the mapping has independently justified error bounds. All scripts here are for isolated simulator research; no CARLA safety authorization.
