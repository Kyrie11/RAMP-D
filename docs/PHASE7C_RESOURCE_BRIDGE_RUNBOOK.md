# Phase7C Resource Bridge — server runbook

Use a NEW empty source directory; no overwriting of previous code, reports or data. All new experiments are diagnostics except the explicitly scoped synthetic finite-grid pretraining production. The Native library used locally was an earlier uploaded binary; compile on server. No new CARLA/SUMO run is required. Commands below are complete; if a step fails keep its actual log and do not force PASS. Run all commands in the same bash session.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_resource_bridge
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_resource_bridge.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_resource_bridge"
PREV="$ROOT/reports/phase7c_resource_training"
TYPED="$ROOT/reports/phase7c_typed_integration/typed_smoke"
HIST="$PREV/resource_smoke"
[ -f "$TYPED/summary.json" ] || TYPED="$NEW/docs/evidence/phase7c_typed_integration/typed_smoke"
[ -f "$HIST/summary.json" ] || HIST="$NEW/docs/evidence/phase7c_resource_training/resource_smoke"
mkdir "$R"

cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/probe_continuous_resource_bridge.py --output "$R/continuous_bridge"
python scripts/audit_rolling_curve_execution.py --source "$R/continuous_bridge" --output "$R/bridge_audit.json"
python scripts/export_resource_curve_evidence.py --source "$R/continuous_bridge" --output "$R/curve_evidence"

python scripts/export_exact_resource_pretraining.py --historical-source "$HIST" --seed-start 174000 --training-families 128 --validation-families 32 --output "$R/exact_smoke"
python scripts/probe_resource_distribution.py --source "$R/exact_smoke" --steps 100 --output "$R/distribution.json"
python scripts/probe_resource_motion_consistency.py --source "$TYPED" --steps 25 --output "$R/motion.json"

REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
PYTHONPATH=python python -m pytest -q tests/test_phase7c_resource_bridge.py tests/test_phase7c_resource_training.py tests/test_phase7c_continuous_integration.py tests/test_phase7c_typed_integration.py | tee "$R/targeted.log"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```

Expected declared bridge 6 certified/2 unknown, 12 episodes/48 cycles/12 inherited; audit 66 slab and 54 suffix replays. Curve 112 candidate-world labels 62 PASS/12 FAIL/38 UNKNOWN; 224 policy labels 75 PASS/39 FAIL/110 UNKNOWN. Exact grid 160 families, 2080 time queries, both classes in both splits. Learning 263 passed 7 deselected; targeted 23 passed with Native library. Small training results may differ slightly with hardware. No general deferral or full SC claims.

## Real resource prediction review (server only, new script not yet tested with WOMD cache)

```bash
C="$ROOT/reports/phase7bc_relation/factual_external"
ORIGINAL_CACHE="$ROOT/reports/factual_500_freshdev"
FACTUAL_RUN="$ROOT/reports/local_radial_7"
WORLD="$ROOT/reports/phase7c_world_integration"
FEEDBACK="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
python scripts/audit_real_resource_joint.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" --persistent-run "$WORLD/9_legacy_additive" --feedback-run "$FEEDBACK" --seed 7 --limit 10 --draws 32 --output "$R/real_resource10"
```
Inspect raw/cache identity, counts of crosswalk and eligible actors, missing truth, dropped roster, future births, logged-xy pose proxy and event counts. If identity fails stop and send error. If smoke is valid, run same command with `--limit 50 --draws 128 --output "$R/real_resource50"`. Crosswalk contact only, not legal permission, true continuous occupancy, counterfactual or independent test; no formal label production. No rerun of old mode training.

## Scoped synthetic production (only after exact smoke and regression pass)

```bash
DATA=/data0/senzeyu2/dataset/RAMP-D/final
mkdir -p "$DATA"
python scripts/export_exact_resource_pretraining.py --historical-source "$HIST" --historical-source "$R/exact_smoke" --seed-start 175000 --training-families 2048 --validation-families 512 --output "$DATA/scoped_resource_grid_v1"
```
Add `--historical-source` for every additional previously inspected exact-resource-grid dataset. The producer checks hashes, seed/content disjointness against supplied rosters, all label values against an independent oracle, both classes per split, and publishes atomically. Expected 2,560 synthetic task families, 33,280 grid queries, no formal/general continuous labels. Do not change generic `training_allowed`, `formal_sc`, or `online_allowed`. Only finite viability, latest grid commitment and completion values are approved for scoped pretraining. Review class/time distribution and holdout before any larger generation. Not the final full WOMD or eight-loss dataset. The complete historical split registry is still absent. Never use validation labels to tune and then call them a final test.

Return all new reports under R, real raw audit output if available, and only summary/digests of production data (large raw data stay server-side). If any step fails, return traceback and preceding outputs. Paper unchanged.
