# Phase 7C World Integration — server runbook

Use new empty source and result directories. Previous weights and data are unchanged. Commands assume `mfrp` and paths reported by user.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_world_integration
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_world_integration.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_world_integration"
PREV="$ROOT/reports/phase7c_persistent_worlds"
C="$ROOT/reports/phase7bc_relation/factual_external"
ORIGINAL_CACHE="$ROOT/reports/factual_500_freshdev"
FACTUAL_RUN="$ROOT/reports/local_radial_7"
OLD="$ROOT/reports/phase7bc_staged"
mkdir "$R"
```

## A. P0/P2, priority: audit existing real trained 9-mode proposal BEFORE and AFTER feedback
```bash
python scripts/audit_persistent_world_expansion.py \
  --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" \
  --persistent-run "$PREV/persistent9_smoke" --feedback-run "$PREV/dynamic_ablation" \
  --kind local_response --feedback-kind geometry_joint_response --seed 7 \
  --limit 50 --budgets 8 16 32 --output "$R/expansion_existing9"
```
No new training. Checks embedded base, checkpoint and cache hashes. Read `mean_represented_mass`, `pre_queries`, `post_queries`, `queries_available`, `pre_zero`, `post_zero`, `changed_bins`. `NO_POSITIVE_PROPOSAL_WITNESS` not a physical impossibility proof. Query roles here are coarse per-actor sampled response, not all SC-critical roles. If residual high, do NOT renormalize or use reduced set as hard support.

## B. P0: matched comparison of proposed movement basis
```bash
for basis in legacy_additive delayed_replacement; do
  python scripts/probe_persistent_actor_modes.py \
    --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" \
    --local-modes 9 --motion-basis "$basis" --limit 50 --epochs 4 \
    --seeds 7 17 27 --output "$R/9_${basis}"
done
python scripts/audit_persistent_world_expansion.py \
  --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" \
  --persistent-run "$R/9_delayed_replacement" --feedback-run "$PREV/dynamic_ablation" \
  --seed 7 --limit 50 --budgets 8 16 32 --output "$R/expansion_replacement9"
```
This dev cohort is reused; real non-oracle causal/control claims not authorized. Do not silently load legacy checkpoints with replacement basis. No full WOMD expansion yet.

## C. P1: audit the nine existing SUMO pairs; no need rerun
```bash
python scripts/audit_sumo_resource_effects.py \
  --source "$PREV"/sumo_gap_* --output "$R/sumo_resource"
```
Expected 9 pairs, 3 seed families; B occupancy 3/3 vs 0/3 per gap group. Sampled occupancy only.

## D. P1: Town06_Opt evidence (CARLA 0.9.16)
Start CARLA in separate terminal if needed: `./CarlaUE4.sh -RenderOffScreen -carla-rpc-port=2000`.
If already switched, first run read-only:
```bash
python scripts/carla_map_preflight.py --host 127.0.0.1 --port 2000 \
  --expected-map Town06_Opt --output "$R/carla_town06_site.json"
```
If mismatch, use a NEW output filename and switch ONLY in an isolated idle asynchronous world with no other ticking client or dynamic actors (map load resets world):
```bash
python scripts/carla_map_preflight.py --host 127.0.0.1 --port 2000 \
  --load-map Town06_Opt --expected-map Town06_Opt \
  --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_town06_switched.json"
```
After usable site >0, run:
```bash
python scripts/carla_actor_trials.py --mode readiness --host 127.0.0.1 --port 2000 \
  --expected-map Town06_Opt --site-prefer-longest --confirm-isolated-world --confirm-exclusive-tick \
  --output "$R/carla_town06_readiness.json"
```
Only if status `DESCRIPTIVE_PRETRIAL_READY_NOT_CALIBRATED`, run a small existing brake smoke:
```bash
python scripts/carla_actor_trials.py --mode smoke --host 127.0.0.1 --port 2000 \
  --expected-map Town06_Opt --site-prefer-longest --confirm-isolated-world --confirm-exclusive-tick \
  --smoke-speed 5 --smoke-maneuver brake --output "$R/carla_town06_brake_smoke.json"
```
No safety certification; no observation label authorization. Return actual Town06 reports. Do not lower 110m site threshold or bypass readiness. Existing local lock is advisory only.

## E. P2/P3 finite planner + Native restricted replay
```bash
python scripts/probe_public_world_planner.py --tasks 60 --output "$R/planner_finite"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/probe_public_world_planner.py --tasks 60 \
  --certificates "$OLD/curve_branch/certificates.json" --output "$R/planner_native"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
Expected finite 60/60 agreement in all four variants, 35 viable, no budget1 false authorization. Old curve early vs late results as acceptance. Python 230 pass, 5 deselected. Native counts depend on test grouping.

## Return
Upload `phase7c_world_integration` reports, especially A/B full summaries/rows, C summary/rows, D actual map/site/readiness/smoke, E finite/Native summaries and tests. Raw cache remains server-side. Actual small WOMD label PNG/JSONL are still useful if available. No paper rewrite, no full data label production yet.
