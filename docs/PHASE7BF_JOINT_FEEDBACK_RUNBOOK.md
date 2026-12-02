# Phase 7BF server runbook — bounded review

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_joint_feedback
mkdir "$NEW"
unzip -q RAMP-D_Phase7BF_joint_feedback.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7bf_joint_feedback"
PREV="$ROOT/reports/phase7be_physical_bridge"
C="$ROOT/reports/phase7bc_relation/factual_external"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7bc_response_path_v3
SAMPLE="$DATA/sample150_bridge_review"
mkdir "$R"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

## A. Existing factual model + current condition response (priority)
Identify the *actual* original cache and prefix-consistent FactualJointModel run. Earlier runbook called these `factual_500_freshdev` and `local_radial_7`; paths not in uploaded archives. Do not make up a path or substitute unrelated weights. Find candidate reports if needed:
```bash
find "$ROOT/reports" -name training_report.json -print
find "$ROOT/reports" -name manifest.json -print
```
Set environment variables to your actual paths before executing:
```bash
: "${ORIGINAL_CACHE:?set ORIGINAL_CACHE to original FactualJointModel cache directory}"
: "${FACTUAL_RUN:?set FACTUAL_RUN to existing checkpoint directory with training_report.json and weights.pt}"
python scripts/probe_joint_response_rollout.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" --epochs 2 --limit 50 --output "$R/joint_feedback"
python scripts/audit_joint_v3_connection.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" --labels "$SAMPLE/response_v3.jsonl" --summary "$SAMPLE/summary.json" --v3-weights "$PREV/v3_50_review/reversible_oracle_7.pt" --limit 100 --output "$R/joint_v3_base"
python scripts/audit_joint_v3_connection.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" --labels "$SAMPLE/response_v3.jsonl" --summary "$SAMPLE/summary.json" --v3-weights "$PREV/v3_50_review/reversible_oracle_7.pt" --adapter-run "$R/joint_feedback" --adapter-kind geometry_joint_response --adapter-seed 7 --limit 100 --output "$R/joint_v3_adapter"
```
Original factual feature settings must match current cache; whole-query mode scorers rejected for prefix-causal use. Both cache files and old checkpoint verified. No exact match -> stop; report mismatch or zero matches, don't relax tolerances. Old external validation is reused development. Hard mean-path event distribution and GRU conditional compatibility are distinct, do not multiply weights or infer full model support. Do not claim full response distribution if zero allowed mass. Logged ego query is offline only. Local fixture command `python scripts/probe_joint_response_rollout.py --fixture --epochs 2 --output "$R/joint_fixture"` is optional software smoke, not real data.

## B. Planning evidence and actual finite search feedback
```bash
python scripts/probe_temporal_teacher_reuse.py --epochs 15 --output "$R/temporal_teacher"
python scripts/probe_search_feedback.py --epochs 15 --output "$R/search_feedback"
```
Return summaries and teacher JSONL. No physical margin or general deferral label from safe-WAIT game. Reuse existing native evidence; no need repeat old weak coalition results. Expected 60/60 exact finite search agreement and 36 viable; numerical learning metrics may vary slightly.

## C. Headless SUMO paired intervention (independent)
```bash
command -v sumo
command -v netconvert
python -c 'import traci; print(traci.__file__)'
for seed in 7 17 27; do
  python scripts/probe_sumo_queue_intervention.py --seed "$seed" --steps 80 --delay 10 --extra 10 --output "$R/sumo_queue_${seed}"
done
```
Runs own headless SUMO via TraCI, no GUI, common seed A/AA/B, no hidden behavior parameters as model features. First replay must match AA and B initial state; actual follow-on change only; sampled collision flags do not provide continuous safety. If TraCI not importable use the installed SUMO Python tools path or matching package; do not change simulator dynamics to force a pass. No real driver causality or sensor labels. Return all trace and summary files.

## D. CARLA 0.9.16 (read-only preflight first)
Launch existing server in a separate terminal as user stated: `./CarlaUE4.sh -RenderOffScreen -carla-rpc-port=2000`.
```bash
python scripts/carla_actor_trials.py --mode inventory --host 127.0.0.1 --port 2000 --output "$R/carla_inventory.json"
python scripts/carla_actor_trials.py --mode site-audit --host 127.0.0.1 --port 2000 --output "$R/carla_site.json"
```
If the world is confirmed isolated, initially asynchronous, and no other ticking client or dynamic actor, existing readiness probe:
```bash
python scripts/carla_actor_trials.py --mode readiness --host 127.0.0.1 --port 2000 --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_readiness.json"
```
Do not run against a shared or already synchronous world. This is not new sensor/awareness labeling; future CARLA paired intervention requires site and sensor-clock proof. Return inventory/site/readiness including failure reports. No need to construct huge simulation datasets yet.

## E. Raw labels and expansion gate
No need rerun successful 150+150 raw audit. Return actual `sample20_clock_v1` JSONL/PNGs and actual `sample150_bridge_review` sample images and summary (or whole sample if manageable). Exact manifest lineage gate must include all prior manifests before building new fresh dev; do not reuse inspected validation. 2000/1000 and full production not authorized until matching raw labels and real joint eval. Future resource geometries need lane/conflict/reversible mapping, and continuous tube certificates; existing sampled crosswalk proxy not all paper resources.

## F. Native regression (before formal integration)
```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
No new Native integration from sampled model. Return report directory and actual small label sample separately. Preserve previous reports and weights.
