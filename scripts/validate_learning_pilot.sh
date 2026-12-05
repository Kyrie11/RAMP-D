#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
OUT="${REPORT_DIR:-$ROOT/reports/phase7bc_delivery/learning_pilot_$(date -u +%Y%m%dT%H%M%SZ)}"
if [ -e "$OUT" ]; then echo 'report dir exists' >&2; exit 4; fi
mkdir -p "$OUT"
python scripts/verify_release.py | tee "$OUT/integrity.log"
python -m pytest -q tests/test_learning_pilot.py tests/test_cosim_map_registration.py tests/test_incident_response.py tests/test_relation_context.py tests/test_marked_transition.py tests/test_temporal_task.py tests/test_task_policy_search.py tests/test_integrated_policy.py tests/test_supervision_unrolled.py tests/test_world_convergence.py tests/test_supervision_finalization.py tests/test_a5_native_discovery.py tests/test_phase7bc_closure.py tests/test_phase7bc_delivery.py tests/test_phase7bc_conditional.py tests/test_phase7bc_parallel.py tests/test_phase7bc_staged.py tests/test_phase7bc_response_evidence.py tests/test_phase7bc_response_path.py tests/test_phase7bc_response_clock.py tests/test_phase7bd_contract.py tests/test_phase7be_world_bridge.py tests/test_phase7bf_joint_feedback.py tests/test_phase7c_persistent_contract.py tests/test_phase7c_world_integration.py tests/test_phase7c_planner_evidence.py tests/test_phase7c_rolling_contract.py tests/test_phase7c_continuous_integration.py tests/test_phase7c_typed_integration.py tests/test_phase7c_resource_training.py tests/test_phase7c_resource_bridge.py tests/test_phase7c_prediction_bridge.py -k "not restricted_native_replay_if_library_supplied and not curved_native_rank_zero_and_late_open_rejected and not curved_conditional_native and not native_observation_malformed_and_copy and not native_moving_obstacle_scope and not native_rolling_inheritance_and_rejection and not native_two_resource_schedule_if_library_supplied and not native_pre_receipt_cannot_delete_world" --junitxml="$OUT/learning.xml" | tee "$OUT/learning.log"
printf '%s\n' 'LEARNING_PILOT_SOFTWARE_PASS_NOT_DATASET_TRAINING_OR_SC' | tee "$OUT/status.txt"
