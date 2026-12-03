# Phase 7C continuous integration runbook

Use a NEW directory; preserve prior reports and weights. This is review-only; no real-vehicle authorization.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_continuous_integration
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_continuous_integration.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_continuous_integration"
PREV="$ROOT/reports/phase7c_rolling_planner"
mkdir "$R"
```

## A. No new data or training cache needed
```bash
python scripts/audit_pooled_response_receipts.py --source "$PREV"/mc50_* --draws 128 --output "$R/pooled_response.json"
python scripts/probe_scoped_training.py --source "$PREV/scoped_smoke" --epochs 25 --output "$R/scoped_training"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```
Expected 49 scenes / 972 actor windows; 222 finite cells and 203 restricted wait targets. No new prediction-model training required. Scope of shared/independent experiment is finite wait, not general Ddefer.

## B. Continuous Native numerical rolling and actual search evidence
```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/probe_rolling_curve_planner.py --tasks 8 --output "$R/rolling_curve"
python scripts/audit_rolling_curve_execution.py --source "$R/rolling_curve" --output "$R/rolling_execution_audit.json"
python scripts/probe_native_curve_feedback.py --source "$R/rolling_curve" --epochs 30 --output "$R/native_curve_feedback.json"
PYTHONPATH=python python -m pytest -q tests/test_phase7c_continuous_integration.py
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
Expected same scoped 5 verified / 3 UNKNOWN, 10 executions / 40 cycles / 10 inherited, 54 world-slab replays. Do not adjust tolerances if a different result appears. Learning warm start uses 4 geometry families only, not a full planner ablation. The candidate generator is scalar nominal optimization, not multiple shooting SQP.

## C. CARLA raw public observation smoke (independent of B)
CARLA must be the dedicated otherwise empty asynchronous Town06_Opt server, no other ticking client. Start with `./CarlaUE4.sh -RenderOffScreen -carla-rpc-port=2000` if not running. The command below spawns only its own stationary ego and LiDAR, temporarily owns synchronous ticks, destroys its own actors and restores world settings. No physical calibration or closed-loop control.
```bash
python scripts/probe_carla_public_lidar.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --steps 12 --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_lidar"
```
Return summary and raw `.bin` frames. Missing or mismatched frames produce UNKNOWN, not an empty actor roster. Nonzero exit with cleanup or clock problem is evidence to retain.

## Return
`pooled_response.json`, `scoped_training/summary.json`, `rolling_curve/` (all 4 files), `rolling_execution_audit.json`, `native_curve_feedback.json`, `carla_lidar/` if run, learning and Native logs. Do not regenerate all labels, retrain motion bases, or authorize online control. Next priorities: explicit CCG resource mapping to actual REA outputs, real observation contract, continuous task families and true paper objective, then common-budget closed loop A/B/C/D.
