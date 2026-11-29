# Phase7BC Policy experiment runbook
Unpack into a NEW directory, retaining the original release manifest. Set `R="$PWD/reports/phase7bc_policy"`; use a new output directory per experiment.

```bash
conda activate mfrp
R="$PWD/reports/phase7bc_policy"; mkdir -p "$R"
set -o pipefail
python scripts/verify_release.py | tee "$R/integrity.log"
REPORT_DIR="$R/learning_regression" bash scripts/validate_learning_pilot.sh
REPORT_DIR="$R/cleanup_regression" bash scripts/validate_cleanup_regression.sh
for seed in 7 17 27; do
  python scripts/run_task_policy_pilot.py --seed "$seed" --output "$R/task_policy_$seed" | tee "$R/task_policy_$seed.log"
done
python scripts/run_protocol_belief.py --output "$R/protocol_belief" | tee "$R/protocol_belief.log"
python scripts/run_task_commitment_game.py --output "$R/task_game"
python scripts/run_partial_margin_teacher.py --output "$R/partial_margin"
python scripts/check_protocol_ambiguity.py --output "$R/ack_ambiguity"
# Existing factual cache manifest; source TFRecords must be accessible
C=/actual/path/to/factual_external
python scripts/check_public_map_context.py --manifest "$C/manifest.json" --temporal-association --limit 50 --output "$R/map_history"
# Native prerequisites: MPFR/GMP development headers and configured simulator dependencies
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release 2>&1 | tee "$R/native_config.log"
cmake --build "$R/native_build" -j4 2>&1 | tee "$R/native_build.log"
export A5_NATIVE_BUILD_DIR="$R/native_build"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
ctest --test-dir "$R/native_build" --output-on-failure | tee "$R/ctest.log"
```

Expected declared reference: 96 runs / 14,592 windows, all actual model hypotheses retained; 1,212 ambiguous event windows and 600 awareness windows. No real-world probability calibration claim. Task policy 120 train / 40 validation generated families; same split across seeds. All 26 feasible instances must replay successfully over full support; 14 finite infeasible instances must not return a safe policy. Root coverage is not full future-cell equivalence. Compare learned versus structural and fixed search budgets; do not select learned by BCE alone. No formal SC authorization. Map association is ranking only, retains ambiguity and truncation; no dynamic signal visibility from logged states. Native and simulator gates are separate.
