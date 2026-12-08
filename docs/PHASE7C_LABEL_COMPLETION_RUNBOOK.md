# Phase7C label completion — bounded development, not final production

All outputs are new directories. Do not overwrite historical caches/checkpoints or write to `/data0/senzeyu2/dataset/RAMP-D/final`. No loss has passed all four gates (calculation, domain coverage, learning, incremental planning value). These commands are development experiments only.

## 0. Deployment
Apply the supplied patch to the exact 987-entry Supervision Quality release, using `git apply --check` first. Verify the new release. Do not force apply on a divergent tree.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
ORIG="$DATA/phase7c_first_training"
L="$DATA/phase7c_four_layer"
P="$ORIG/protocol_h8"
A="$ORIG/protocol_h8_audit/summary.json"
OLD="$ROOT/reports/phase7c_four_layer"
FIRST="$ROOT/reports/phase7c_first_training"
R="$ROOT/reports/phase7c_label_completion"
D="$DATA/phase7c_label_completion"
CACHE="$ORIG/factual_2000_1000"
mkdir -p "$R" "$D"
python -m pytest -q tests/test_phase7c_label_completion.py tests/test_phase7c_response_distribution.py tests/test_phase7c_four_layer.py tests/test_common_factual_feature_contract.py tests/test_phase7c_task_information.py tests/test_learning_pilot.py tests/test_supervision_unrolled.py tests/test_supervision_finalization.py tests/test_incident_response.py tests/test_temporal_task.py tests/test_phase7bf_joint_feedback.py
```

## 1. Reproduce actual local diagnostics (no simulator or Native required)
```bash
python scripts/audit_response_distribution.py --source "$P" --audit-receipt "$A" --labels "$L/response" --fit "$OLD/fit" --draws 8 --seed 701 --output "$R/distribution"
python scripts/audit_public_world_filter.py --source "$P" --audit-receipt "$A" --output "$R/filter"
python scripts/audit_response_mechanism_coverage.py --output "$R/coverage_declared"
python scripts/audit_finite_decision_teacher.py --output "$R/decision"
```
The filter uses a fixed candidate and exact declared response mechanism, synthetic partial position observations (0.5 m Gaussian noise), and own release observation with 2% error; these are diagnostic choices, not real sensor calibration. All 24 proposal IDs retained; not a live Planner interface. The observation-free baseline must retain the uniform prior. Omitted observation is not observed silence. Check out-of-bank flags separately. The finite teacher is an exact finite grid diagnostic, not general continuous deferral or margin. The stress mechanism traces are review-only.

## 2. Raw/cache first sampled motion parity before training
```bash
python scripts/audit_factual_raw_event_parity.py --cache "$CACHE" --per-split 15 --seed 811 --output "$R/raw_event_parity"
python scripts/audit_factual_task_signals.py --cache "$CACHE" --fit "$FIRST/factual_17" --output "$R/factual17_signals"
python scripts/audit_factual_task_signals.py --cache "$ROOT/reports/factual_500_freshdev" --fit "$ROOT/reports/local_radial_7" --output "$R/old7_signals"
```
Last command assumes the original cache path from the common-factual runbook; never substitute an unrelated cache. Inspect source masks, raw/cache threshold discrepancies, cohort counts and randomly selected known-hit/no-hit/ambiguous plots. A raw/cache discrepancy is REVIEW, not permission to smooth or relabel. The weak full-window legacy count includes other actor classes; vehicle-only event views have different denominators. Speed statistics are not brake/intent labels. Public proximity is only a CV proxy, not formal task criticality. Raw source paths must still be accessible from the original manifest. No model changes are needed for these audits.

## 3. Matched development training (only after parity and meaningful coverage review)
One seed initially for plumbing and effect inspection. Same cache, configuration, validation, seed, optimization budget and device for all three arms. These auxiliary weights are starting points, not optimized values. Do not use common_factual holdout to tune them. Keep the existing Base checkpoint intact. If development is positive repeat seeds 7/17/27 and reserve a fresh independent holdout before any promotion. Do not simultaneously enable legacy weak-event loss and new partial-start loss.

```bash
COMMON=(--cache "$CACHE" --indexed-cache --epochs 10 --batch-size 2 --hidden 64 --modes 3 --neighbors 16 --lr .001 --device cpu --threads 2 --motion-context --local-history --objective radial_laplace --selection nll)
python scripts/train_factual.py "${COMMON[@]}" --seed 17 --output "$R/base17"
python scripts/train_factual.py "${COMMON[@]}" --seed 17 --mode-quality-weight .1 --mode-quality-temperature .2 --output "$R/mode17"
python scripts/train_factual.py "${COMMON[@]}" --seed 17 --partial-start-weight .1 --output "$R/start17"
for arm in base17 mode17 start17; do
  python scripts/audit_factual_task_signals.py --cache "$CACHE" --fit "$R/$arm" --output "$R/${arm}_signals" || exit 1
done
```
Compare NLL, joint minADE, Top1 ADE, mode gap, partial support score, Brier identification bounds, class-conditional event errors and public relevance strata. Do not accept a mode-vote score as full continuous event probability. The new training path is tested on synthetic fixtures only locally. Actual WOMD effects require these server runs. Next test controlled missing-history with existing `scripts/train_stale_adapter.py` on a fixed dev roster; use its existing contract and unchanged truth, not the new start target as a replacement for motion.

## 4. Fill only missing response mechanisms, in review directories
The existing A/AA/B SUMO probe now allows a common post-release hold pulse, shared by all arms, to test stop/restart; no source changes with option absent. It does not create real driver intent or legal permission. Separate scenario groups by seed/gap/pulse mechanism before training. The following is a small coverage screen, not a final training set.

```bash
mkdir -p "$D/sumo"
for seed in 131 137; do
  python scripts/probe_sumo_queue_intervention.py --seed "$seed" --net-gap 4.5 --steps 160 --settle-steps 20 --delay 15 --extra 30 --output "$D/sumo/train_${seed}_reference" || exit 1
  python scripts/probe_sumo_queue_intervention.py --seed "$seed" --net-gap 4.5 --steps 160 --settle-steps 20 --delay 15 --extra 30 --shared-hold 80 105 --output "$D/sumo/train_${seed}_pulse" || exit 1
  python scripts/probe_sumo_queue_intervention.py --seed "$seed" --net-gap 7.5 --steps 160 --settle-steps 20 --delay 30 --extra 100 --output "$D/sumo/train_${seed}_late" || exit 1
done
python scripts/probe_sumo_queue_intervention.py --seed 149 --net-gap 8.0 --steps 160 --settle-steps 20 --delay 15 --extra 30 --shared-hold 75 110 --output "$D/sumo/dev_149_pulse"
python scripts/audit_sumo_pair_evidence.py --source "$D/sumo"/train_* --output "$R/sumo_train_replay"
python scripts/audit_sumo_pair_evidence.py --source "$D/sumo"/dev_* --output "$R/sumo_dev_replay"
python scripts/audit_response_mechanism_coverage.py --sumo-source "$D/sumo"/train_* "$D/sumo"/dev_* --output "$R/coverage_sumo"
```
If a probe fails, preserve the trace; review before proceeding. Actual duration after eligibility may not increase simply by delaying ego. The coverage audit uses a sampled low-speed/net-gap proxy, not legal eligibility. Straight lanes cannot demonstrate genuine 2-D reentry; use the existing projected rule pair and route-conditioned Waymax review pipeline from `docs/PHASE7C_FOUR_LAYER_RUNBOOK.md` section 3. Its future-route privilege remains review-only. Do not admit any of these traces automatically. Dynamic CARLA detection needs actual detection association and frame alignment; ray returns remain ray evidence. Existing static replay does not produce detection labels. No CARLA restart required for steps 0–3.

## 5. Acceptance and final production gate
Return all summaries, sampled figures, rows for failed/rare cases, three training reports and any SUMO raw replay receipts. For general Deadline and Margin, retain the original Native teacher identity and use a new independent full-support solver run; never replace D_defer with known-branch start time. For posterior integration use shadow ranking only after calibration on actual public observations, retain every verifier world and explicit unrepresented uncertainty, regenerate candidate-conditioned rollouts from the current prefix. The four acceptance gates are per label contract, not a software test count. Final generation remains blocked; do not create `/data0/senzeyu2/dataset/RAMP-D/final` from this release.
