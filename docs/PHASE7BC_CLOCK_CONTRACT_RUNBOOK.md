# Phase7BC Clock Contract — server runbook

Use a NEW checkout and new output dirs. Existing `sample20` may be partial after the error; retain for forensic comparison, never train on it. No full-label export.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_response_clock
mkdir "$NEW"
unzip -q RAMP-D_Phase7BC_response_clock.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
BASE="$ROOT/reports/phase7bc_relation/factual_external/manifest.json"
S="$ROOT/reports/phase7bc_converge/transition_labels"
R="$ROOT/reports/phase7bc_response_clock"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7bc_response_path_v3
mkdir "$R"
mkdir -p "$DATA"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```
Expected 197 passed, 5 deselected (Native dependent). The previous server build passed; new native full regression still recommended (see last section).

## A. Required small sample and exported consistency audit

```bash
test -s "$BASE"
python scripts/export_response_contract_sample.py --manifest "$BASE" --scenes-per-split 20 --stride 10 --output "$DATA/sample20_clock_v1"
python scripts/verify_response_contract_sample.py --sample-dir "$DATA/sample20_clock_v1" --output "$R/sample_contract_audit.json"
```
Inspect `clock_review.jsonl`: accept only clock policy; if a split has no valid anchors export must fail. Ordinary jitter passes; >=200ms gaps rejected individually, historical gaps truncate historical span. All selected records must replay. Other source/geometry problems must be reported, never bypass hashes. Output `summary.json` required. Return complete `sample20_clock_v1` (small) and audit JSON; inspect samples manually/raw source before B. `EXPORTED_CONSISTENCY_PASS_NOT_RAW_LABEL_OR_TRAINING_AUTHORIZATION` is an internal label audit, not independent geometry truth. No resampling, no synthetic labels for missing data. 30 samples ≈ 3s, not exact 3s. No automatic label scaling.

## B. After A visual and numeric review only: bounded diagnostic training

```bash
python scripts/audit_response_path.py --labels "$DATA/sample20_clock_v1/response_v3.jsonl" --summary "$DATA/sample20_clock_v1/summary.json" --output "$R/v3_sample20_clock_v1" --epochs 8
```
Seven reported outputs per seed: no_history, history, recurrent_history (zero dynamic), reversible_oracle (leader), signal_oracle, joint_oracle, history_matched_proposal (train-only abstract leader library). 3 seeds. Fixed threshold sweep and scene bootstrap. Oracle uses true future conditions only offline. Signals NOT fed to deployable proposal. No comparison to old frozen full start model on same inputs yet; no checkpoint promotion. If no positives/negatives in subgroup, treat metric as insufficient; report counts. Do not enlarge until results accepted.

## C. Independently reproducible declared FP analysis

```bash
python scripts/audit_response_false_positives.py --source "$S/source_runs.jsonl" --output "$R/declared_fp_audit"
```
Expected same SHA256 and metrics as included evidence (minor floating point variation possible). If source missing, regenerate with `python scripts/export_joint_transition_labels.py --output "$R/declared_grid" --horizon 8`, then point S there. Do not use hidden delay as input. No need to rerun prior schedule smoke unless regression fails.

## D. Native full regression (new source checkout)

```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
python scripts/native_multi_actor_microcase.py --time-aligned --output-dir "$R/aligned_native"
```
Native no skipped tests. Conditional geometry positive only; closed guard and static obstacle UNKNOWN, missing posterior atom UNKNOWN. Return logs. Do not change default verification or promote weights. Do not execute older 2000/1000 manifest expansion until explicit decision after sample review.
