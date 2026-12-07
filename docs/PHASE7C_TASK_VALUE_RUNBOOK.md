# Phase 7C Task Value — server runbook

Do not overwrite prior reports or weights. The new release changes diagnostics and opt-in scheduling; it does not alter the independent verifier's physical constraints, train formal REA weights, or establish CARLA L3. All commands from the existing git checkout. Use distinct output dirs; probes refuse existing directories.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
git pull --ff-only
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PREV="$ROOT/reports/phase7c_robust_bridge"
LAST="$ROOT/reports/phase7c_dynamic_management"
CLOSED="$ROOT/reports/phase7c_closed_loop"
R="$ROOT/reports/phase7c_task_value"
mkdir -p "$R"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
PERSISTENT_RUN="$ROOT/reports/phase7c_world_integration/9_legacy_additive"
FEEDBACK_RUN="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
BASE_RUN="$ROOT/reports/local_radial_7"
ADAPTER="$CLOSED/stale_physics_7"
```

## P1/P3 — existing results and new fairer root ablation

No Native integration needed for legacy selector replay (imports may load Native). The exact recorded verifier table is oracle-only. `same_order_as_cheap` is reconstructed, not a previously logged ordering. Do not use the legacy audit for gated V2 runs.

```bash
python scripts/audit_dynamic_decision.py --source "$LAST/dynamic_12" --history "$LAST/integrated_history_on" --output "$R/legacy_12_replay.json"
python scripts/audit_dynamic_decision.py --source "$LAST/dynamic_24" --output "$R/legacy_24_replay.json"
```

V2 changes the public root motion and statistical heading/size convention. For slow/direction_change it also changes the physical task: all worlds share the first velocity until the next declared phase. Do NOT pool V1 and V2 as paired tasks. No true hidden future goes into prediction. Preserve 3s prediction (6s task) and explicitly evaluate uncovered suffix via the verifier. Pre/post use matched proposal assignments and seed. Cheap-first triggers after four candidate checks only if the search still needs work; `--stop-impossible` is a necessary finite-bank condition, not physical infeasibility. It returns UNKNOWN and never removes worlds. Keep all results including failures.

```bash
common=(--prefix-v2 --gated --cheap-checks 4 --stop-impossible \
 --persistent-run "$PERSISTENT_RUN" --feedback-run "$FEEDBACK_RUN" \
 --factual-run "$BASE_RUN" --stale-adapter-run "$ADAPTER")
python scripts/probe_dynamic_task_value.py "${common[@]}" --budget 10 --max-checks 12 --output "$R/dynamic_v2_12"
python scripts/audit_dynamic_online_value.py --source "$R/dynamic_v2_12" --output "$R/dynamic_v2_12_audit.json"
python scripts/probe_dynamic_task_value.py "${common[@]}" --budget 20 --max-checks 24 --output "$R/dynamic_v2_24"
python scripts/audit_dynamic_online_value.py --source "$R/dynamic_v2_24" --output "$R/dynamic_v2_24_audit.json"
python scripts/audit_dynamic_structure.py --source "$R/dynamic_v2_12" --output "$R/dynamic_structure.json"
```

If interrupted, `families.json` is saved per completed family; run audit with `--partial` only when summary is absent, and don't count unrun families as pass. `--families start slow direction_change return` can isolate families in separate new output dirs. Compare actual order, matched pre/post assignments, gate-trigger counts, first bundle checks, and delivered certificate curves. Prediction-only scores are not hard support. No formal checkpoint is generated.

Numeric management only (no neural rolling inference in this probe; no actual actuator). `--closed-loop --managed-budget 10` uses the synchronous managed scheduler; 24 checks permits the fixed root search. This explicitly does NOT prove full learned dynamic rolling closed loop. The existing legacy managed_start had unlimited root check budget (24 actual checks), despite the root ablation's 12 cap.

```bash
python scripts/probe_dynamic_task_value.py --prefix-v2 --families start --closed-loop --managed-budget 10 --budget 20 --max-checks 24 --output "$R/managed_start_budgeted"
```

For genuine refinement-solvable examples reuse prior `tube_refine` reports: one of three was fine-bank UNKNOWN then certified after proposal. To reproduce the time-budgeted proposal with the actual Native library (not necessary to regenerate already correct evidence):

```bash
python scripts/probe_budgeted_tube_refinement.py --source "$PREV/tube_refine" --output "$R/refinement_review" --budgets 1 5 20 --proposal-min-seconds 2 --verification-reserve-seconds 2
```

No claims about general deferral deadline from receipt-grid labels; distinguish optimistic search-retirement by UNKNOWN vs actual fixed-cell FAIL. Future work: dynamic interaction under paired ego actions, per-world protocol-conditioned prediction, current resource history in a non-saturated dynamic return task, and cross-family learning. Don't run static history-on again just to reproduce zero reentry scores.

## P2 — existing partial labels, no expensive raw regeneration

```bash
OLD_DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_consolidation
EXPANDED=/data0/senzeyu2/dataset/RAMP-D/phase7c_closed_loop/derived_2000_1000
RECOVERED=/data0/senzeyu2/dataset/RAMP-D/phase7c_task_readiness/mapfree_rejected
python scripts/train_indexed_start_diagnostic.py --index "$OLD_DATA/label_index" --geometry "$EXPANDED" --recovery "$RECOVERED" --output "$R/start_partial.json"
```

This small categorical first-event diagnostic uses the original split and all 61,908 start references, excluding completely uninformative rows from the objective. It emits metrics, not released weights. Map-free scope has missing geometry explicitly encoded. Partial Brier bounds need not show improvement even when known-only AP increases. No formal training release and no new source data.

## P0 — no further same-profile repetitions

Existing 8-step residuals are empirical only. Need distinct speed/command/steering regimes, control history, response holdout, independently justified state estimation and intersample bound, a freshly generated certificate, then actual repeated 100ms plant conformance and independent replay. Do not directly inflate DIST or reinterpret a velocity finite difference as instantaneous acceleration. Use previous Dynamic Management and Consolidation CARLA calibration runbooks for probe flags; no new CARLA experiment was run in this release.

## Regression

```bash
PYTHONPATH=python:scripts python -m pytest -q tests/test_phase7c_task_value.py tests/test_phase7c_dynamic_management.py tests/test_phase7c_consolidation.py tests/test_phase7c_closed_loop.py tests/test_phase7c_task_readiness.py
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

Upload V2 `families.json`, `summary.json`, audits, `start_partial.json`, managed run results, learning logs. No need to resend unchanged raw WOMD or ROADWork. If possible also provide a small real dynamic multi-agent sequence with complete actor roster, ego action intervention pairs, event/receipt time and ground truth separated from public input; actual checkpoints are only available on the server. Keep paper unchanged.
