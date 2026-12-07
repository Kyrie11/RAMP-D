# Phase 7C Dynamic Task Validation & Certified Policy Management
All outputs must be fresh directories. No new hard bounds, no real vehicle authorization. Existing Git workflow; preserve prior reports and dataset sources.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
git pull --ff-only
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PREV="$ROOT/reports/phase7c_robust_bridge"
LAST="$ROOT/reports/phase7c_consolidation"
CLOSED="$ROOT/reports/phase7c_closed_loop"
R="$ROOT/reports/phase7c_dynamic_management"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_dynamic_management
mkdir -p "$R" "$DATA"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
STATE_SOURCE="$ROOT/reports/phase7c_state_search/carla_state"
PERSISTENT_RUN="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK_RUN="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
BASE_RUN="$ROOT/reports/local_radial_7"
ADAPTER="$CLOSED/stale_physics_7"
```

## 1. P1/P3 Dynamic root task benchmark (priority)

```bash
python scripts/probe_dynamic_task_value.py --output "$R/dynamic_12" \
  --budget 10 --max-checks 12 \
  --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" \
  --factual-run "$BASE_RUN" --stale-adapter-run "$ADAPTER"
python scripts/audit_dynamic_structure.py --source "$R/dynamic_12" --output "$R/dynamic_structure.json"
python scripts/probe_dynamic_task_value.py --output "$R/dynamic_24" \
  --budget 20 --max-checks 24 \
  --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" \
  --factual-run "$BASE_RUN" --stale-adapter-run "$ADAPTER"
```
Compare fresh CV/base/feedback and delayed CV/anchor/adapter separately. Same bank, full support and cap, all methods use identical independent verifier. Fixed uses order; all nonfixed use same bundle selector and world-specific nominal window penalty, optionally common predictive score. No claim that learned modes are rule-conditioned. Public history is declared synthetic and stationary at root; movement is bounded box translation, not full interacting vehicle dynamics. No formal training release. `reference_records` contains possible ego occupancy outer intervals, not certified free intervals. If no checkpoint, omit all four checkpoint flags; only Fixed, Cheap, CV, CV delayed will run. Do not substitute random weights for formal comparisons.

Optional managed execution check on first family:
```bash
python scripts/probe_dynamic_task_value.py --output "$R/dynamic_managed_start" --limit 1 --closed-loop
```
This runs a separate inherited numerical execution from first certified policy, not a learned-method closed-loop comparison. Context revocation returns UNKNOWN; a new complete context and a valid continuation/rank contract must be constructed before executing again. Do not treat revocation as proof that stopping is safe.

## 2. P1 History-conditioned ranking integration
```bash
python scripts/probe_integrated_state_cycle.py --source "$STATE_SOURCE" \
 --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" --factual-run "$BASE_RUN" \
 --extended-ablation --stale-comparison --stale-adapter-run "$ADAPTER" --delay-seconds 1.5 \
 --history-on --limit 1 --output "$R/integrated_history_on"
python scripts/audit_integrated_state_cycle.py --source "$R/integrated_history_on" --output "$R/integrated_history_on_audit.json"
```
Compare to prior `integrated_stale`. This optional score adds sampled reentry-overlap upper proxy, not an independent collision probability. Stationary other actor is insufficient to prove history benefit. For fresh control comparison repeat identical args without `--history-on` into new output. Old base_delayed/feedback_delayed remain no-current-other ablations, not full stale predictors.

## 3. P0 State residual audit
```bash
python scripts/audit_tracking_state_residuals.py --sources "$LAST"/cal_*_v18 --output "$R/state_residuals.json"
```
Use separate sequences by speed/command/history for fitting, calibration, final evaluation. Next use same isolated CARLA command from consolidation Runbook, set `--warmup-target-speed` 1.8 or 2.5, `--calibration-ticks` 8/12 (subject to headroom), `--calibration-rate` 0.1/0.25/0.4 and `--calibration-profile` hold/rise/fall/triangle/pulse. Keep errors and cleanup logs; stop if isolated world or headroom checks fail. No disturbance update based on extrema alone. A validated model/measurement/actuation bound is required for a new certificate, not a post-hoc tolerance. No physical L3/L4 approval in this release.

## 4. P2 Existing supervision audit and ROADWork grouping
```bash
OLD_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_consolidation
EXPANDED=/data0/senzeyu2/dataset/RAMP-D/phase7c_closed_loop/derived_2000_1000
RECOVERED=/data0/senzeyu2/dataset/RAMP-D/phase7c_task_readiness/mapfree_rejected
python scripts/audit_consolidated_index.py --index "$OLD_DATA/label_index" --geometry "$EXPANDED" --recovery "$RECOVERED" --output "$R/index_audit.json"
python scripts/group_roadwork_visual.py --source "$OLD_DATA/roadwork_visual" --output "$DATA/roadwork_video_groups"
```
All references remain training_allowed=false; separate source-specific authorized existing training paths may be reused. New video grouping mixes original official train/val into a new development split and must NOT be reported as official GPS or independent site test. Quarantine unbound video IDs; retain original official files. Use metadata to design interventions, not infer actual effective rule, recipient belief or metric geometry.

## 5. Regression
```bash
PYTHONPATH=python:scripts python -m pytest -q tests/test_phase7c_dynamic_management.py tests/test_phase7c_consolidation.py
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```
Return `$R` (especially dynamic family tables, both root budget results, history-on scores, calibration residuals, index audit, tests) and `$DATA/roadwork_video_groups/summary.json`. Existing official model weights, C++ kernel and paper unchanged.
