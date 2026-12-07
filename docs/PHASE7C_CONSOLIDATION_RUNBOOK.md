# Phase 7C consolidation runbook

Use your existing repository, overlay this release locally, review git diff, commit/push, then pull on server. Do not overwrite reports or raw datasets. Commands below use new output directories. Stop on hash/identity failures, preserve failure evidence; do not regenerate manifest to hide mismatches.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
git pull --ff-only
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PREV="$ROOT/reports/phase7c_robust_bridge"
CLOSED="$ROOT/reports/phase7c_closed_loop"
LAST="$ROOT/reports/phase7c_task_readiness"
R="$ROOT/reports/phase7c_consolidation"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_consolidation
CLOSED_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_closed_loop
LAST_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_task_readiness
EXPANDED="$CLOSED_DATA/derived_2000_1000"
RECOVERED="$LAST_DATA/mapfree_rejected"
RW=/data0/senzeyu2/dataset/ROADWork
STATE_SOURCE="$ROOT/reports/phase7c_state_search/carla_state"
PERSISTENT_RUN="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK_RUN="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
BASE_RUN="$ROOT/reports/local_radial_7"
mkdir -p "$R" "$DATA"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
```

## P1 highest priority: existing weights + captured prefix
Check all input paths and checkpoint hashes. Do not use an unrelated run. Historical command source: Phase7C Actuator Contract section 14.3 in user Markdown. If missing, send directory listing and report; do not retrain blindly.

```bash
for f in "$STATE_SOURCE/state_logs.json" "$STATE_SOURCE/summary.json" "$PERSISTENT_RUN/summary.json" "$PERSISTENT_RUN/local_response_7.pt" "$FEEDBACK_RUN/summary.json" "$FEEDBACK_RUN/geometry_joint_response_7.pt" "$BASE_RUN/training_report.json" "$BASE_RUN/weights.pt"; do test -f "$f" && echo "OK $f" || echo "MISSING $f"; done
python scripts/probe_integrated_state_cycle.py --source "$STATE_SOURCE" --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" --factual-run "$BASE_RUN" --extended-ablation --output "$R/integrated_history"
python scripts/audit_integrated_state_cycle.py --source "$R/integrated_history" --output "$R/integrated_history_audit.json"
python scripts/probe_integrated_state_cycle.py --source "$STATE_SOURCE" --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" --factual-run "$BASE_RUN" --prefer-inherited --output "$R/integrated_inherited"
python scripts/probe_integrated_state_cycle.py --source "$STATE_SOURCE" --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" --factual-run "$BASE_RUN" --extended-ablation --stale-comparison --stale-adapter-run "$CLOSED/stale_physics_7" --delay-seconds 1.5 --limit 1 --output "$R/integrated_stale"
```
Last command requires original adapter.pt and summary.json matching base hash. Run without --stale-adapter-run if missing to get CV/anchor comparison only. These are stationary-obstacle declared numeric tasks; no causal resource-history effect or real CARLA certificate. Do not use inherited mode for the primary prediction ablation (it skips later scoring).

## P2: reuse, do not regenerate
```bash
python scripts/audit_mapfree_recovery.py --geometry "$EXPANDED" --recovery "$RECOVERED" --output "$R/mapfree_audit.json"
python scripts/build_phase7c_label_index.py --geometry "$EXPANDED" --recovery "$RECOVERED" --output "$DATA/label_index"
python scripts/audit_roadwork_annotation_groups.py --root "$RW" --output "$R/roadwork_groups.json"
python scripts/audit_roadwork.py --root "$RW" --samples-per-split 6 --output "$R/roadwork_alignment.json"
python scripts/extract_roadwork_semantics.py --root "$RW" --alignment "$R/roadwork_alignment.json" --work "$DATA/roadwork_visual" --output "$R/roadwork_semantics.json"
```
If existing extractor returns REVIEW_REQUIRED_SPLIT_OVERLAP, preserve it; do not bypass. Need task-level video/location disjoint split, image/mask alignment before actual auxiliary training. Index is review only, source paths are server absolute paths. For training, define the common feature subset and masks, approve separately. No eight-head full production yet. Use only already-approved dataset-specific training paths for independent baseline training.

## P3
```bash
python scripts/probe_anytime_acceptance.py --output "$R/anytime_acceptance.json"
python scripts/audit_sc_branch_impact.py --source "$LAST/task_matrix" --output "$R/sc_matrix_impact.json"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```
`refine_pending()` must run before execution of first control; use returned current control/certificate, not original result. Optional `plan(...,refine_inherited=True,soft_seconds=...)` compares fixed suffix objective; not with prefer_inherited. Soft budgets do not interrupt native calls. Keep original task binding unchanged; new supports must be certified independently.

## P0: CARLA independent empirical response sweep
Do not run simultaneous exclusive-tick probes. Start isolated CARLA Town06_Opt first. Example new low-speed sequences:
```bash
common=(--host 127.0.0.1 --port 2000 --expected-map Town06_Opt --experimental-ackermann --ackermann-warmup --ackermann-prime-drive --ackermann-accel-limit 1.0 --warmup-settle --warmup-max-ticks 80 --warmup-spawn-distance 10.0 --confirm-isolated-world --confirm-exclusive-tick)
for profile in hold rise fall triangle pulse; do
  out="$R/cal_${profile}_v18"
  python scripts/probe_carla_planner_actuation.py "${common[@]}" --warmup-target-speed 1.8 --calibration-ticks 8 --calibration-rate .25 --calibration-profile "$profile" --output "$out" || break
  python scripts/audit_ackermann_calibration.py --source "$out" --output "$out/audit.json" || break
done
```
Preserve any failure, verify cleanup before further runs. The profile gate is not a safety certificate. Repeat on distinct admissible initial conditions/speeds and rates, using fresh names. Holdout must use whole distinct traces, not randomly split ticks. For the first sweep:
```bash
python scripts/audit_tracking_response_model.py --train "$R/cal_hold_v18" "$R/cal_rise_v18" "$R/cal_fall_v18" --holdout "$R/cal_triangle_v18" "$R/cal_pulse_v18" --output "$R/tracking_response.json"
```
Check CLI auditor accepts the episode directory; fit is diagnostic, no disturbance changes. For actual L3 later, measure instantaneous state/acceleration and sample error separately, declare tracking envelope, independently certify new domain, then multi-cycle actual execution. L4 requires real rule event, receipt, common strategy and actual plant visualization.

Return integrated summary + episodes/audit, label index summary (not all rows), roadwork groups/alignment/semantics, anytime report, learning, CARLA trace/audit and response fit. Missing files: send actual path listings. 
