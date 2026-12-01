# Phase7BC Conditional server instructions
All commands from `/home/senzeyu2/code/RAMP-D`. Preserve previous reports; back up old source, install ZIP source into a clean tree (with existing reports kept separately), verify manifest before training. Do not overwrite historical experiment folders or edit the manifest. If a new output folder exists, use a new run suffix rather than removing results.

```bash
cd /home/senzeyu2/code/RAMP-D
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
OLD="$ROOT/reports/phase7bc_finalize"
GRID="$ROOT/reports/phase7bc_converge"
PREV="$ROOT/reports/phase7bc_delivery"
C="$ROOT/reports/phase7bc_relation/factual_external"
RUN="$ROOT/reports/local_radial_17"
AD="$ROOT/reports/phase7bc_supervision/start_7/start_time_integrated_average.pt"
PAIRS="$ROOT/reports"
R="$ROOT/reports/phase7bc_conditional"
mkdir -p "$R"
python scripts/verify_release.py | tee "$R/integrity.log"
for f in "$C/manifest.json" "$C/summary.json" "$C/training.jsonl" "$C/validation.jsonl" "$GRID/transition_labels/source_runs.jsonl" "$GRID/transition_labels/training.jsonl" "$GRID/transition_labels/validation.jsonl"; do
  test -s "$f" || { echo "Missing $f" >&2; exit 2; }
done
```
`PAIRS=reports` was correct when run from ROOT. No old inventory needed. No new input path placeholders.

## A — factual response
```bash
python scripts/probe_factual_following.py --cache "$C" --epochs 8 --output "$R/factual_following"
```
Expected same source identities and counts as report; minor numerical variation possible. Not final held-out evidence. Do not adopt based solely on ADE.

## B/D — actual Native proof and conditional execution diagnostic
```bash
cmake -S "$ROOT" -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j4
export A5_NATIVE_BUILD_DIR="$R/native_build"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
python scripts/check_native_ctest.py --build "$R/native_build" --output "$R/ctest"
python scripts/run_curved_branch.py --output "$R/curve_branch"
python scripts/export_curved_branch_teacher.py --certificates "$R/curve_branch/certificates.json" --output "$R/branch_teacher"
python scripts/replay_curved_execution.py --certificates "$R/curve_branch/certificates.json" --output "$R/curve_execution"
```
Expected root rank 1, two rank-0 children, 4s accepted, late information no common tail within fixed class, 12 scoped labels, 6 simulated executions, 3 explicit rejection types. General deferral/full SC false.

## C — five-objective declared training
```bash
python scripts/train_scoped_world.py --source "$GRID/transition_labels" --epochs 8 --output "$R/scoped_world"
```
The command performs fresh source replay. It does not consume current real/factual checkpoint or general mathematical labels; no full training grant. Compare with independent Direct Joint reports under GRID. Do not change frozen defaults based on this pilot.

## Regression
```bash
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q tests/test_phase7bc_conditional.py tests/test_phase7bc_delivery.py tests/test_release_integrity.py --junitxml="$R/conditional.xml" | tee "$R/conditional.log"
REPORT_DIR="$R/learning_regression" bash scripts/validate_learning_pilot.sh
python scripts/run_continuous_corridor.py --output "$R/continuous"
python scripts/replay_continuous_corridor_native.py --source "$R/continuous/summary.json" --output "$R/continuous_native"
export RAMPD_RESTRICTED_SOURCE="$R/continuous/summary.json"
export RAMPD_RESTRICTED_CERTS="$R/continuous_native"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
Upload summaries, labels, certificates, weights, JUnit and rejection traces under the new report root. Native zero skips still required. The previous Delivery server A75 gate is conditional, not full SC.
