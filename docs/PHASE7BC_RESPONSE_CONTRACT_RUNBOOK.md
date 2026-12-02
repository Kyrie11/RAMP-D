# RAMP-D Phase7BC response contract — staged server runbook

新目录部署，不覆盖旧源码或 reports，不修改 manifest 强行通过。所有输出目录必须是新的；失败后保留失败目录、改用新目录复跑。使用 mfrp (Python 3.10) 和原有 Waymo protobuf/Torch/Native dependencies。

## A. 新源码 / pure regression / old-label repeat

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_response_contract
mkdir "$NEW"
unzip -q RAMP-D_Phase7BC_response_contract.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
OLD="$ROOT/reports/phase7bc_staged"
BASE="$ROOT/reports/phase7bc_relation/factual_external/manifest.json"
R="$ROOT/reports/phase7bc_response_contract"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7bc_response_contract_v2
mkdir "$R"
mkdir -p "$DATA"
for p in "$BASE" "$OLD/derived_all_manifest/raw_queue_context.jsonl" "$OLD/derived_all_manifest/summary.json" "$OLD/task_heads/labels.jsonl" "$OLD/task_heads/weights.pt" "$OLD/curve_branch/certificates.json"; do test -s "$p" || { echo "Missing: $p" >&2; exit 4; }; done
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
python scripts/audit_response_evidence.py --labels "$OLD/derived_all_manifest/raw_queue_context.jsonl" --summary "$OLD/derived_all_manifest/summary.json" --output "$R/old_label_audit"
python scripts/audit_task_head_scores.py --task-dir "$OLD/task_heads" --certificates "$OLD/curve_branch/certificates.json" --output "$R/task_score_audit"
```
Expected: pure 183 pass/5 deselected on local versions, v1 label counts exactly train 363/6738/2950 val 161/4214/1866 (positive/negative/ambiguous), task known44/positive6/unknown10, 6 top1. GPU not required; numerical metrics vary with Torch version. Old-label run is diagnostic, no weight changes.

## B. Raw v2 labels (current audited 800 manifest)

```bash
python scripts/export_response_evidence.py --manifest "$BASE" --output "$DATA/manifest800_original"
python scripts/audit_response_evidence.py --labels "$DATA/manifest800_original/response_v2.jsonl" --summary "$DATA/manifest800_original/summary.json" --output "$R/v2_original" --max-scenes-per-split 150
python scripts/export_response_evidence.py --manifest "$BASE" --output "$DATA/manifest800_rolling" --rolling-stride 10
python scripts/audit_response_evidence.py --labels "$DATA/manifest800_rolling/response_v2.jsonl" --summary "$DATA/manifest800_rolling/summary.json" --output "$R/v2_rolling" --max-scenes-per-split 150 --max-rows 60000
```
If row cap fails, keep output and choose smaller cap (e.g. 50 scenes per split) and a new output path. No training permission. Check source hashes, count per split and known/ambiguous, horizon and anchors, age strata .8/2/3 seconds, leader and signal subgroups, compare oracle vs cutoff-only and constant, report exact cohort. Original/rolling deterministic scene caps are for diagnostic compute, not final evaluation. No score target guaranteed. For visual review sample scene+anchor from both positive and negative/ambiguous examples, plot boxes at cutoff and later sampled times, candidate lane/leader, projected gap and event support; never infer receipt or physical continuous clearance from these plots. Send summary.json from each directory, a reproducible stratified subset of v2 rows with source hashes, not raw TFRecords.

## C. Native fresh build (can run independently of raw data)

```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
Require native no skips/failures; independent native full suite counts may differ from prior 1248 due to test discovery; send JUnit all groups. New aligned mode is optional and pure fixture tested; no default replacement, add real certificate time-aligned multi-actor cases before freeze.

## D. Expand only after B/C accepted (bounded 2000 train / 1000 fresh dev)
This base manifest carries its existing exclusions. Before the following command compare every historical development manifest against the new selection and exclude any additional historical dev IDs/digests; no record-id-only result is a log-family independence proof. Do not use training_20s until a parent-log identity policy is audited. Do not use testing, validation_interactive or tf_example for model selection. New dev is not final test.

```bash
SCENARIO=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
python scripts/build_response_manifest.py --base-manifest "$BASE" --scenario-root "$SCENARIO" --train-limit 2000 --validation-limit 1000 --max-shards 40 --output "$DATA/manifest_2000_1000.json"
python scripts/export_response_evidence.py --manifest "$DATA/manifest_2000_1000.json" --rolling-stride 10 --output "$DATA/response_2000_1000"
python scripts/audit_response_evidence.py --labels "$DATA/response_2000_1000/response_v2.jsonl" --summary "$DATA/response_2000_1000/summary.json" --output "$R/v2_2000_1000" --max-scenes-per-split 150 --max-rows 60000
python scripts/export_derived_supervision.py --manifest "$DATA/manifest_2000_1000.json" --all-raw --queue-context --output "$DATA/factual_geometry_2000_1000"
```
D is opt-in after review, not current acceptance required. `--all-raw` all selected manifest records, not entire WOMD. The raw geometry export can be large. Do not overwrite WOMD raw data or copy labels into its official split folders. Training authorization remains false for review-only v2. Next compare original frozen start model on exactly the same target and cohort (adapter not yet delivered), actual proposed-world responses and planning usefulness under full-support verifier. Hold back independent evaluation. No automatic promotion of new weights.
