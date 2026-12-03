# Phase 7C rolling planner — server reproduction

Use an empty new source directory. Keep historical reports. Commands are review-only; do not start global label generation or overwrite weights.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_rolling_planner
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_rolling_planner.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_rolling_planner"
PREV="$ROOT/reports/phase7c_planner_evidence"
WORLD="$ROOT/reports/phase7c_world_integration"
C="$ROOT/reports/phase7bc_relation/factual_external"
ORIGINAL_CACHE="$ROOT/reports/factual_500_freshdev"
FACTUAL_RUN="$ROOT/reports/local_radial_7"
FEEDBACK="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
mkdir "$R"
```

## A. Run actual finite rolling planner, objective feedback, controller smoke
```bash
python scripts/probe_receding_public_planner.py --tasks 60 --output "$R/rolling"
python scripts/probe_objective_search_feedback.py --epochs 15 --output "$R/objective_feedback"
python scripts/probe_actuated_joint_context.py --output "$R/actuated.json"
```
Expected: 60 objective reference checks, 240 root comparisons, 164 completed declared episodes, 598 cycles, 222 unique cells. This is not continuous SC. 480 controller world-ticks, no permit without swept proxy; the proxy is not a certificate.

## B. Real cache statistical review (do not retrain first)
```bash
for sample_seed in 11 23 37; do
  python scripts/audit_sampled_joint_worlds.py \
    --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" \
    --persistent-run "$WORLD/9_legacy_additive" --feedback-run "$FEEDBACK" \
    --seed 7 --sample-seed "$sample_seed" --limit 50 --draws 64 128 \
    --output "$R/mc50_${sample_seed}"
done
```
If resources are constrained start with limit 10. Keep actor_rows.jsonl and summary.json; compare *paired_vs_sample_pre*, not just exact_pre. Report known positives and all time endpoints. Same real dev set, not independent test. MC rare-event errors remain possible; no inference of impossible behavior from zero samples. If this fails report actual error; do not change checkpoint bindings. New basis is optional, not a precondition to integration:
```bash
python scripts/probe_persistent_actor_modes.py \
  --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" \
  --local-modes 9 --motion-basis mixed_progress_restart --limit 50 \
  --epochs 4 --seeds 7 17 27 --output "$R/mixed9"
```

## C. Native and typed smoke evidence
```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/audit_native_policy_evidence.py --source "$PREV/native_lazy" --output "$R/native_replay.json"
python scripts/build_supervision_catalog.py --native "$PREV/native_lazy" "$R/native_replay.json" --output "$R/native_catalog.json"
python scripts/export_scoped_supervision_smoke.py \
  --rolling "$R/rolling" --actuated "$R/actuated.json" \
  --native "$PREV/native_lazy" --native-audit "$R/native_replay.json" \
  --sumo-rows docs/evidence/phase7c_persistent_worlds/sumo_pair_evidence.jsonl \
  --sumo-summary docs/evidence/phase7c_persistent_worlds/sumo_audit_summary.json \
  --output "$R/scoped_smoke"
```
Expected 825 typed review records; 0 general deferral, 0 actual sensor, 0 full SC labels. Known observation clocks are distinct from learned general deferral. No formal training authorization. Native replay from different numerical builds may differ; retain the discrepancy.

## D. CARLA existing records, no rerun needed to reproduce discrepancy
```bash
python scripts/audit_carla_brake_sweep.py --source "$PREV" --output "$R/carla_brake_sweep.json"
PYTHONPATH=python PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_a65_carla_conformance.py
```
Do not calibrate from these data. Next CARLA campaign should fix blueprint, physics, initial speed, gear, throttle release, actual brake and substepping; log matched dt and physical substep settings, multiple intermediate brake levels, coast baseline and repeated trials. No claim that the torque comparison is a physical upper bound. Observation data need actual sensor/message interface and timestamp receipts; existing script only captures actor/actuator data. No new simulator experiments in this release.

## E. Regression
```bash
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
Expected Python learning 242 pass/5 deselected. Return rolling, objective_feedback, actuated, mc50 summaries and actor rows, scoped_smoke summary/representative rows, Native audit and tests, brake sweep. If optional mixed9 is run return summary and review weights. No need to resend entire WOMD.
