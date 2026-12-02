# Phase 7BC response-path review — server runbook

Do not run the old 2000/1000 expansion yet. No automatic training authorization or default weight replacement. Keep all previous reports and raw WOMD unchanged. New source directory, new output paths. The v3 export is review-only and capped at 150 scenarios per official split, not a full generator. Initial run: 20/split, then at most 150/split only after visual/numeric sample acceptance.

## A. Deploy and regression

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_response_path
mkdir "$NEW"
unzip -q RAMP-D_Phase7BC_response_path.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7bc_response_path"
OLD="$ROOT/reports/phase7bc_staged"
S="$ROOT/reports/phase7bc_converge/transition_labels"
BASE="$ROOT/reports/phase7bc_relation/factual_external/manifest.json"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7bc_response_path_v3
mkdir "$R"
mkdir -p "$DATA"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

Expected Python regression 192 passed, 5 deselected in local environment. No silently accepted skips in Native regression. If a command fails, retain output and use a new path for a repeat.

```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
python scripts/native_multi_actor_microcase.py --time-aligned --output-dir "$R/aligned_native"
```

The optional aligned path must pass independent replay, produce conditional geometry-only positive, and UNKNOWN for closed guard and static wall. The old default path remains unchanged. This is not a moving real vehicle benchmark or full SC.

## B. Reproduce declared-only diagnostics (can run independently of raw replay)

```bash
for p in "$S/source_runs.jsonl" "$S/training.jsonl" "$S/validation.jsonl" "$OLD/eight_routed/summary.json" "$OLD/eight_routed/diagnostic_weights.pt" "$OLD/task_heads/summary.json" "$OLD/task_heads/labels.jsonl" "$OLD/curve_branch/certificates.json"; do test -s "$p" || { echo "Missing: $p"; exit 4; }; done
python scripts/probe_response_residual.py --source "$S/source_runs.jsonl" --output "$R/declared_residual"
python scripts/probe_final_schedule.py --source "$S" --prior "$OLD/eight_routed" --task "$OLD/task_heads" --certificates "$OLD/curve_branch/certificates.json" --output "$R/schedule_smoke" --updates 8 --audit-batches 32 --replay-task
```

If the source grid is missing, regenerate into a NEW directory and point S to it: `python scripts/export_joint_transition_labels.py --output "$R/declared_grid" --horizon 8`. The three hashes must equal `eight_routed/summary.json` source_hashes. Local grid was byte-identical. Prior diagnostic checkpoint, not untouched independent checkpoint, is used for all three schedules. Shared-task audit: 32 batches, 3 seeds for continuation; no validation-based weight selection. The optional --replay-task requires Native; local task evidence was hash-bound but not regenerated.

## C. Small raw V3 audit (first and required; 40 total scenarios)

```bash
test -s "$BASE"
python scripts/export_response_contract_sample.py --manifest "$BASE" --scenes-per-split 20 --stride 10 --output "$DATA/sample20"
```

Return `summary.json`, `samples/` (JSON+PNG), `geometry_review.jsonl` (or representative rows plus its hash). Keep `response_v3.jsonl` locally. If output has no signal/long-wait positive samples, do not invent them; report absent strata. All selected source records have to replay, invalid geometry anchors recorded as rejection, no hidden skip. Inspect every stratum: missing labels, target support, leader relationship, reopening/reblocking, fixed reference gap vs physical clearance, signal transitions, actor footprint, births, occupancy count upper bounds. No permission or continuous clearance from sampled polygons. Source v2 outputs remain unchanged. V3 source is 10 Hz, 30-sample forecast; nonmatching clocks fail rather than silently resample.

## D. Only after C sample inspection: bounded diagnostic training

```bash
python scripts/audit_response_path.py --labels "$DATA/sample20/response_v3.jsonl" --summary "$DATA/sample20/summary.json" --output "$R/v3_sample20" --epochs 8
```

The four candidates are same-cohort no-history, history, reversible leader oracle, and history-matched training-library conditional path proposal. Signal paths are exported/reviewed but are not yet a learned input to this v3 diagnostic. Library paths are reanchored abstract condition sequences, not a physical world or complete posterior. The proposal uses training-only paths and validation cutoff features (logged proxies, not ego perceptions); no realized validation future is used in its forecast. Outputs include known-outcome AP, Brier, scene-cluster bootstrap AP differences, stopped leader and long wait subgroups. Report unavailable proposal coverage; do not compare across unequal cohorts. The same-sample adaptation of the previously frozen full ordinary start model is still required before replacement. No statistical threshold guarantees performance; a negative result is valid evidence.

If and only if the sample20 contract is accepted, repeat at a new output path, at most 150 per split, then train as above. This is a bounded recheck on the existing inspected manifest, not the prior 2000/1000 expansion or fresh external evaluation. A manifest-wide historical exclusion registry and source-family/site independence review are prerequisites for final training and fresh validation. Do not execute old D expansion now.

## E. Return bundle

Upload R/learning, native logs/regression, aligned_native/review.json, declared_residual/summary.json, schedule_smoke/summary.json and audit/summary.json, v3_sample20/summary.json if run, plus DATA/sample20/summary.json and samples/ and representative geometry rows. No raw WOMD required. No new CARLA/SUMO evidence in this release; use the existing integration tools only after these contracts are accepted.
