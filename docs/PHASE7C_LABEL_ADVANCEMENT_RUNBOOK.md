# Phase7C label advancement — server procedure

Deploy the new ZIP in a new empty directory or apply the matching patch from the 1005-entry release; verify `python scripts/verify_release.py`. Keep original result directories and weights. No new WOMD scale, no final directory output.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
CACHE="$DATA/phase7c_first_training/factual_2000_1000"
OLD="$ROOT/reports/phase7c_label_completion"
R="$ROOT/reports/phase7c_label_advancement"
mkdir -p "$R"
python scripts/audit_label_round_receipts.py --reports "$OLD" --output "$R/receipts.json"
python scripts/audit_factual_raw_event_parity.py --cache "$CACHE" --per-split 30 --seed 812 --output "$R/raw_event_replay"
python scripts/audit_paired_factual_arms.py --cache "$CACHE" --fits "$OLD/base17" "$OLD/mode17" "$OLD/start17" --device cpu --output "$R/paired_frozen"
python scripts/audit_sumo_transition_pilot.py --train "$OLD/sumo_train_replay" --dev "$OLD/sumo_dev_replay" --output "$R/sumo_transition"
```
The frozen evaluation fixes report binding; it does NOT remove CPU/CUDA training confounding. If deciding treatment effects, repeat Start on CPU with the same flags as original CPU Base; `--device cpu` below is deliberate. For multi-seed confirmation choose new held-out families before training, do not tune on original 561 or common locked benchmark.

```bash
COMMON=(--cache "$CACHE" --indexed-cache --epochs 10 --batch-size 2 --hidden 64 --modes 3 --neighbors 16 --lr .001 --device cpu --threads 2 --motion-context --local-history --objective radial_laplace --selection nll)
python scripts/train_factual.py "${COMMON[@]}" --seed 17 --partial-start-weight .1 --output "$R/start17_cpu"
python scripts/audit_paired_factual_arms.py --cache "$CACHE" --fits "$OLD/base17" "$OLD/mode17" "$R/start17_cpu" --device cpu --output "$R/paired_cpu"
```
Check weight identity, event positive AP/Brier, soft-vs-hard support and paired Brier identification interval. Bootstrap is by exact validation scene, not independent family inference. A negative paired Brier interval vs CV is not a negative interval vs Base. New raw audit should preserve exact thresholds and report any coordinate/category problems, not make them pass by changing thresholds. Do not run Combined yet.

For controlled stale diagnostics use the existing raw rolling manifest and base/cache binding. `STALE_MANIFEST` must be a fresh held-out manifest as specified in `docs/PHASE7C_CLOSED_LOOP_RUNBOOK.md`; do not use the cache's 11-step histories for 1.5 s delays. Example after setting that variable:

```bash
python scripts/train_stale_adapter.py --manifest "$STALE_MANIFEST" --base-cache "$CACHE" --base-run "$OLD/base17" --epochs 3 --batch-size 2 --train-cap 500 --validation-cap 300 --seed 7 --diagnose-physics --output "$R/stale_physics_7"
```
This is a separate offline diagnostic, not a recommendation to train another default adapter. For fair degradation across ages use common corruptible actor roster, identical future targets, report selection counts, anchor oracle offline only.

SUMO: current seven pairs sufficient for a narrow transition diagnostic, not final coverage. Reuse exact existing raw A/AA/B runs for audit; no new simulator required for the receipt-based pilot. To collect actual eligible long waits, configure declared explicit gate/holding mechanism independently of ego release; record controller decision if using it as eligibility. If studying uncertain response, do not force its truth into public input. Keep same seed/config/actor identities and independent dev families, collect 2D route/resource topology with real simulator geometry. Existing projected/Waymax review remains scoped; do not equate projected progress with 2D interactions. Do not relax the 0.5 m threshold to improve counts without a separately declared contract.

Related regression:
```bash
python -m pytest -q tests/test_phase7c_label_advancement.py tests/test_phase7c_label_completion.py tests/test_phase7c_response_distribution.py tests/test_phase7c_four_layer.py tests/test_common_factual_feature_contract.py tests/test_phase7c_task_information.py tests/test_learning_pilot.py tests/test_supervision_unrolled.py tests/test_supervision_finalization.py tests/test_incident_response.py
```
Return `receipts.json`, `raw_event_replay/`, `paired_frozen/`, `paired_cpu/`, `start17_cpu/training_report.json` and weights, `sumo_transition/`, optional stale diagnostics. Fixed-budget Native shadow planner only after common evaluation and task/resource bridge on the same declared task support, no probability pruning. No final generation command authorized.
