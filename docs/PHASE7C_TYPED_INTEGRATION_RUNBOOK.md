# Phase 7C typed integration server runbook

Deploy in a new directory. Use `set -euo pipefail` and do not overwrite previous report directories. No full-label or online authorization.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_typed_integration
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_typed_integration.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_typed_integration"
PREV="$ROOT/reports/phase7c_continuous_integration"
ROLL="$ROOT/reports/phase7c_rolling_planner"
SUMO="$ROOT/reports/phase7c_persistent_worlds"
E=docs/evidence/phase7c_typed_integration
mkdir "$R"
```

## A. Continuous replay and actual candidate teacher

```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/probe_rolling_curve_planner.py --tasks 8 --output "$R/rolling_v2"
python scripts/audit_rolling_curve_execution.py --source "$R/rolling_v2" --output "$R/rolling_v2_audit.json"
python scripts/export_curve_training_evidence.py --source "$R/rolling_v2" --output "$R/curve_training"
python scripts/probe_budgeted_curve_selection.py --source "$R/curve_training" --budgets 6 10 --output "$R/budget_compatible.json"
```

Expected declared v2 reference: 8 tasks, 5 certified/3 UNKNOWN; 40 plant cycles; 44 full suffix replays, 54 slab/support checks, 10 inherited cycles. 112 root candidate cells, 224 candidate policies, 5 finite prefix intervals. Candidate ranking under budget may vary in timing, not permission/support. Never tune verifier tolerances to match counts. Existing legacy report can be audited separately but lacks full policy history.

## B. Eight-loss typed smoke; no raw WOMD expansion

Reuse existing 9 SUMO raw pairs and the previous scoped review data. If a source directory is not present, use the evidence copies supplied in the release (`$E/sumo_pairs`, `$E/carla_lidar_server`, `docs/evidence/phase7c_rolling_planner/actuated.json`, `docs/evidence/phase7c_rolling_planner/smoke_release`) or locate the original actual source. Do not substitute a different scope.

```bash
python scripts/audit_sumo_pair_evidence.py --source "$SUMO"/sumo_gap_* --output "$R/sumo_pairs"
python scripts/audit_carla_lidar_receipt.py --source "$PREV/carla_lidar" --output "$R/lidar_audit.json"
python scripts/export_typed_supervision_smoke.py \
  --sumo "$R/sumo_pairs" \
  --actuated "$ROLL/actuated.json" \
  --finite "$ROLL/scoped_smoke" \
  --curve "$R/curve_training" \
  --lidar "$PREV/carla_lidar" \
  --output "$R/typed_smoke"
python scripts/probe_typed_supervision_losses.py --source "$R/typed_smoke" --steps 25 --output "$R/typed_losses.json"
```

Expected 845 typed rows; 4,320 Joint/Occupancy points, 1,440 pair effects, 464 declared event marks, 1,856 declared message marks, 222 finite viability, 203 restricted wait, 76 known Native candidate labels and 44 component-lower rows. 5 finite prefix bounds; real detection/general deferral/full SC 0. The diagnostics do not train the production REA. A zero gradient within a valid interval is normal; do not manufacture a point target.

## C. CARLA raw measured clocks and static semantic teacher

Use Town06_Opt, CARLA 0.9.16, exclusive idle asynchronous world, no other dynamic actors or ticking client. The following scripts spawn only temporary experiment actors, perform static sensing, clean up and restore settings. Do not use their outputs to actuate Planner. The semantic teacher is a new server-only experiment; it may fail due to missing blueprint, site or frame, which must be recorded. An unhit target remains unknown, not a detector negative or free space.

```bash
python scripts/probe_carla_public_lidar.py --host 127.0.0.1 --port 2000 \
  --expected-map Town06_Opt --steps 12 --confirm-isolated-world --confirm-exclusive-tick \
  --output "$R/carla_lidar_v2"
python scripts/audit_carla_lidar_receipt.py --source "$R/carla_lidar_v2" --output "$R/lidar_v2_audit.json"
python scripts/probe_carla_semantic_visibility.py --host 127.0.0.1 --port 2000 \
  --expected-map Town06_Opt --steps 8 --confirm-isolated-world --confirm-exclusive-tick \
  --output "$R/carla_semantic_teacher"
```

Return both raw files and summary. Actual semantic hits should be checked; no expected hit counts are asserted. A/AA/B static configurations share the target, ego and sensor; B adds a stationary blocker. These are ray hit samples, not full geometric occlusion or object detection supervision. Keep teacher IDs separate from online inputs.

## D. Regressions

```bash
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
PYTHONPATH=python python -m pytest -q tests/test_phase7c_continuous_integration.py tests/test_phase7c_typed_integration.py
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```

Return rolling_v2 summary/roots/path_evidence/episodes, independent audit, curve_training, budget_compatible, typed_smoke summary and typed_losses, CARLA raw and semantic data, Native/learning reports. Full dataset expansion remains unapproved; do not rerun old GRU or basis search merely to unblock this phase.
