# Phase 7C persistent world proposals — bounded server review

Do not overwrite original reports or default weights. No full training, formal SC, or closed-loop authorization. Use the existing `mfrp` environment. Extract ZIP into a new directory.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_persistent_worlds
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_persistent_worlds.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_persistent_worlds"
PREV="$ROOT/reports/phase7bf_joint_feedback"
C="$ROOT/reports/phase7bc_relation/factual_external"
ORIGINAL_CACHE="$ROOT/reports/factual_500_freshdev"
FACTUAL_RUN="$ROOT/reports/local_radial_7"
mkdir "$R"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

## A. Actual original checkpoint and common cohort

```bash
python scripts/audit_joint_feedback_receipt.py --source "$PREV" --output "$R/joint_receipt.json"
python scripts/probe_persistent_actor_modes.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" --local-modes 5 --limit 50 --epochs 4 --seeds 7 --density --ablate --output "$R/persistent5_smoke"
python scripts/probe_persistent_actor_modes.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" --local-modes 9 --limit 50 --epochs 4 --seeds 7 --output "$R/persistent9_smoke"
python scripts/probe_joint_response_rollout.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" --limit 50 --epochs 2 --seeds 7 --ablate --output "$R/dynamic_ablation"
```

These are logged-ego reused-dev reviews, not online predictions. Independent knot density integration is a diagnostic of original likelihood, not a physical motion generator. If smoke results are meaningful, repeat with `--seeds 7 17 27` and fresh output names; compare AP, Brier, allowed-set zero mass and nonzero bins, ADE and likelihood within the same density family, not just smoother loss. Factorized proposal NLL is pre-feedback; never use it as an exact coupled-world NLL. `--aux`, `--temperature`, `--epsilon` can be varied one at a time with same seed and cohort. No promotion if hard support/trajectory quality worsens. Existing factual binding must pass; don't relax. Return summaries, weights and original cache/checkpoint metadata; if manageable return a bounded cache subset with manifest/summary from actual exporter, not manually fabricated metadata.

## B. SUMO: audit the old actual pairs and run tight-gap controls

```bash
python scripts/audit_sumo_pair_evidence.py --source "$PREV/sumo_queue_7" "$PREV/sumo_queue_17" "$PREV/sumo_queue_27" --output "$R/sumo_old_audit"
for gap in 2.6 3.5 5.5; do
  for seed in 7 17 27; do
    python scripts/probe_sumo_queue_intervention.py --seed "$seed" --steps 80 --delay 10 --extra 10 --net-gap "$gap" --settle-steps 20 --output "$R/sumo_gap_${gap}_${seed}"
  done
done
python scripts/audit_sumo_pair_evidence.py --source "$R"/sumo_gap_* --output "$R/sumo_new_audit"
```

Initial spacing is only the spawn command; audit actual post-settling gaps and states. Stop if A/AA or pre-intervention history differs. No forced compliance for followers; compare first displacement, velocity, entry/exit and final position, not only first hit. Simulated causal evidence is not WOMD causal truth; lane-interval occupancy is a sampled proxy. No observation or formal planning label from these trials.

## C. CARLA map failure recovery

The last Town10HD_Opt survey had best straight 95 m, required 110 m, zero eligible sites. Do not weaken the site contract merely to pass. First read-only inventory:
```bash
python scripts/carla_map_preflight.py --host 127.0.0.1 --port 2000 --output "$R/carla_maps.json"
```
Choose exact available map ID from that report, in a dedicated idle asynchronous world. A map load is a destructive simulation reset, only when both isolation/exclusive tick are confirmed and no active actors/sensors exist:
```bash
: "${CARLA_TEST_MAP:?set exact available map ID after review}"
python scripts/carla_map_preflight.py --load-map "$CARLA_TEST_MAP" --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_new_site.json"
python scripts/carla_actor_trials.py --mode readiness --host 127.0.0.1 --port 2000 --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_readiness.json"
```
Only continue if the site and readiness pass. No new CARLA sensor labels in this release.

## D. Reuse finite task evidence; scoped catalog
```bash
python scripts/export_temporal_teacher_evidence.py --source "$PREV/temporal_teacher" --output "$R/temporal_cells"
python scripts/build_supervision_catalog.py --sumo "$R/sumo_old_audit" "$R/sumo_new_audit" --temporal "$R/temporal_cells" --output "$R/supervision_catalog.json"
```
Expected 240 original finite task families and 4964 public information cells. Grid wait deadline is NOT general continuous deferral. Physical margin and general deferral explicitly null. Keep family split. Catalog only records evidence availability and hashes; it is not an eight-objective training dataset. Existing factual and Native receipts remain valid in their own scope. No all-data generation yet.

## E. Native regression after import fix
```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
Local: 224 learning passed, five deselected; first Native shard 513 passed with uploaded binary, not fresh build. Return full report, actual sample V3 JSONL/PNGs as previously requested, and actual raw-cache metadata. Preserve all failure logs. Do not proceed to formal planner or all-label production based on fixture tests alone.
