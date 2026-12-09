# Phase7C Consumer V4 — reuse and matched qualification

Development only. No new label semantics, no new training grant, no overwrite of the published release. V3 results: 30 SUMO captures, frozen Base loses to CV on every held-out pair, zero effect in first 3s, 20/30 by 6s. Native 14/14 originals linked: do not rerun. CARLA upload has roster only; recover existing capture first. The provided preparation guard audit reuses archived predictions; do not retrain it. Validation has been examined, so all following evaluations are development evidence; freeze a separate final test before model tuning.

## 0. Setup
```bash
conda activate mfrp
OLDROOT=/home/senzeyu2/code/RAMP-D
ROOT=/home/senzeyu2/code/RAMP-D_consumer_v4
mkdir "$ROOT"
unzip /tmp/RAMP-D_phase7c_consumer_v4.zip -d "$ROOT"
cd "$ROOT"
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
FINAL="$DATA/final/model_independent_v1_repaired"
D="$DATA/phase7c_coverage_extension"
R0="$OLDROOT/reports/phase7c_coverage_extension"
Q="$OLDROOT/reports/phase7c_consumer_v4_$(date +%Y%m%d_%H%M%S)"
FIRST="$OLDROOT/reports/phase7c_first_training"
BASE="$FIRST/factual_17"
CACHE="$DATA/phase7c_first_training/factual_2000_1000"
PREV="$OLDROOT/reports/phase7c_robust_bridge"
mkdir -p "$Q"
```
Set these paths to actual existing data/checkpoints if different. Never substitute incompatible weights. Each output must be new. Stop and preserve logs on failure.

## 1. Existing CARLA capture recovery (not regeneration)
```bash
find "$D" -maxdepth 2 -name admission.jsonl -path '*/ray_v3_*/*' -print
```
Set DD to actual capture directory printed above (parent of admission.jsonl). If it exists:
```bash
python scripts/audit_existing_ray_coverage.py --source "$DD" --output "$Q/ray_review"
```
Requires complete ledger; retains every failure and checks source/survey/roster and raw evidence. Incomplete ledger is a blocker, not permission to infer successes. If no capture was ever made, use original survey and frozen roster (training 73 345 416; validation 146 367), a fresh DD and the V3 procedure:
```bash
RR="$R0/ray_v2_20261209_180737"
DD="$D/ray_v4_$(date +%Y%m%d_%H%M%S)"
python scripts/produce_dynamic_ray_coverage.py plan --survey "$RR/ray_sites.json" --training 73 345 416 --validation 146 367 --min-site-separation-m 50 --output "$Q/ray_roster.json"
python scripts/produce_dynamic_ray_coverage.py execute --survey "$RR/ray_sites.json" --roster "$Q/ray_roster.json" --host 127.0.0.1 --port 2000 --confirm-isolated-world --confirm-exclusive-tick --output "$DD"
python scripts/audit_existing_ray_coverage.py --source "$DD" --output "$Q/ray_review"
```
Only isolated Town06_Opt. Preserve all partial results and cleanup failures. 30 configurations planned, not guaranteed. No detection/awareness/occlusion labels inferred from zero returns. C3 real observation likelihood still needs matched public inputs and supported measurement target.

## 2. SUMO response consumer — no new simulation
```bash
for seed in 7 17 27; do
  python scripts/audit_sumo_response_consumer.py --source "$D/sumo_views" --fit "$BASE" --epochs 3 --seed "$seed" --output "$Q/sumo_response_$seed" || break
done
```
Original raw captures must remain at source roster paths. Frozen Base; existing JointResponseRollout, same initialized weights, same family schedule, original joint_nll and causal_response_term. 3s complete factual histories and 6s paired common-root history, logged ego candidate as offline query, no future non-ego inputs. The root history may be short and uses ORACLE_STATE_BASELINE. Compare CV/Base/joint_only/joint_plus_pair on same windows (different windows from V3). Family macro metrics by mechanism, 1/2/3/6s pair error and zero baseline. Joint-only vs joint-plus-pair isolates the effect of existing paired loss; both use arm-wise factual losses. Three epochs diagnostic only. No new response labels or new grant. Retain zero turns, do not force nonzero. If neither model improves, do not tune repeatedly on these validation families. Saved checkpoints are review-only and bound to original Base. Do not upload full checkpoints unless needed; retain on server.

## 3. Projected official-split and truncation consumer
```bash
python scripts/audit_projected_masked_consumer.py --release "$FINAL" --cache "$CACHE" --fit "$BASE" --output "$Q/projected_consumer"
```
Existing source bytes/catalog and labels, formal family split, masks for each available arm and common comparison. Raw comparison/mark replay; frozen CV/Base scoring, 3s and extrapolated 6s, no full-window rejection. Reports missing cache rows, actual valid denominator, arc delta distinct from XY delta, sampled longitudinal occupancy (not continuous physical occupancy). Rule hypotheses from declared candidate are not realized observations. Default no optional Start adapter; do not confuse low-speed adapter or zero initialized context with full conditional model. This step is scoring and consumer qualification, not a newly trained Projected model or event likelihood fit. It may be expensive but does not regenerate labels.

## 4. Matched planning development audit, only after inspecting C3
Use the original Native library and existing task source. If the diagnostic response arms show no credible benefit, do not promote them. To measure their planning ranking contribution, preselect seed 7 rather than best validation seed:
```bash
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
python scripts/run_matched_managed_qualification.py --source "$PREV/tube_refine" --fit "$BASE" --response "$Q/sumo_response_7" --cases 0:slow 1:direction_change 2:return --budget 45 --max-checks 64 --output "$Q/matched_search"
```
If response arms not available omit --response (then original 3s cheap/CV/Base comparison only, not comparable to 6s run). With response all arms use 6s forecast. Same candidates, task, root soft budget, max checks, independent full-world verification. Root certificate replay after search is outside root budget, report separately. Numerical execution across declared worlds, not physical CARLA or independent test. Compare joint-only vs joint-plus-pair and cheap/CV/base. No negative viability label from uncommitted/UNKNOWN. Historical task families, no automatic C4 or training grant. Does not yet test Event/Observation or Margin/Deadline contribution. No new Native teacher generation. If native loading fails preserve logs and fix environment, not verifier.

## 5. Return evidence
Copy report JSON/JSONL, roster, admission, logs, images only to Q (raw captures/checkpoints stay on server). The Q ray_review packet should include recovered actual coverage and raw-replay summaries, not just roster. Return Q via tar.gz. Do not repeat V3 native transfer, Preparation training, existing WOMD/Waymax projections or existing SUMO captures. Never overwrite FINAL. Remaining genuine gaps: real observation likelihood public inputs, responsive turn/reentry if required by task, independent continuous candidates and restricted deferral proofs, matching task-head consumers and genuinely held-out C4. Deterministic protocol/geometry/exact teachers can be reused directly; unknown is not negative; no learned pruning of support.
