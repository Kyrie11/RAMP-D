# Phase7C Four-layer supervision — scoped completion and audit

Base: exact supplied RAMP-D(1).zip, 959 hashes. This release adds a declared
conditional REA branch, not a replacement for the factual 2D checkpoint or
production Planner. Preserve reports/checkpoints/raw data. Apply patch on the
matching Git base (check first), commit/push locally and pull on server. Use a
new output suffix for repeats. No simulator/native rebuild needed for section 1.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
FIRST="$ROOT/reports/phase7c_first_training"
INFO="$ROOT/reports/phase7c_task_information"
QUALITY="$ROOT/reports/phase7c_training_quality"
PREV="$ROOT/reports/phase7c_robust_bridge"
DATA=/data0/senzeyu2/dataset/RAMP-D
ORIG="$DATA/phase7c_first_training"
R="$ROOT/reports/phase7c_four_layer"
L="$DATA/phase7c_four_layer"
OLD_DATA="$DATA/phase7c_consolidation"
CLOSED="$DATA/phase7c_closed_loop"
RECOVERED="$DATA/phase7c_task_readiness/mapfree_rejected"
SCENARIO=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
ROAD=/data0/senzeyu2/dataset/ROADWork
P="$ORIG/protocol_h8"
A="$ORIG/protocol_h8_audit/summary.json"
CACHE="$ORIG/factual_2000_1000"
EM="$CLOSED/manifest_2000_1000.json"
mkdir -p "$R" "$L"
```

## 1. First priority: reuse and train the conditional response branch

```bash
python scripts/export_four_layer_response.py --source "$P" --audit-receipt "$A" --output "$L/response"
python scripts/train_four_layer_response.py --source "$P" --audit-receipt "$A" --labels "$L/response" --epochs 20 --prior-epochs 40 --seed 7 --output "$R/fit"
python scripts/audit_response_censor_views.py --labels "$L/response" --fit "$R/fit" --output "$R/censor.json"
python scripts/audit_four_layer_inventory.py --first "$FIRST" --info "$INFO" --fit "$R/fit" --output "$R/inventory"
```

Expected exact source hashes are in `docs/evidence/phase7c_four_layer/label_summary.json`.
Use the original audit; do not regenerate solely to pass the binding. 432 runs,
216 initial matched pairs, 2694 first eligible-motion episodes; 1800/894 train/dev,
3852/1904 risk steps. 0 natural censored episodes in this grid. Administrative
views at 1/2/4/8 risk ticks are evaluation only and reuse the same 894 episodes.
No new independent samples. 24 declared joint hypotheses per family, same
prior across candidate arms; 0.5 s tick, not WOMD 0.1 s. Conditional hazards use
hypothesized private state and reaction profile, NOT an online observed true
profile. Deterministic threshold rollout is one representative path per
hypothesis, not sampling the full hazard distribution. Fit public mixture
weights in a separate stage; no gradient through the discrete controller. Keep
exact and profile-age empirical policies as reference; neural model and fitted
prior have no demonstrated improvement over them. No automatic weight promotion.
`formal_sc=false`, `online_allowed=false`, `real_world_training_allowed=false`.

## 2. Factual and derived labels (reuse, then inspect)

```bash
python scripts/audit_consolidated_index.py --index "$OLD_DATA/label_index" --geometry "$CLOSED/derived_2000_1000" --recovery "$RECOVERED" --output "$R/index_replay.json"
python scripts/replay_derived_sample.py --source "$CLOSED/derived_2000_1000" --manifest "$EM" --samples 30 --check-direct-geometry --output "$R/geometry_replay.json"
python scripts/train_indexed_start_diagnostic.py --index "$OLD_DATA/label_index" --geometry "$CLOSED/derived_2000_1000" --recovery "$RECOVERED" --output "$R/start_proxy.json"
python scripts/audit_factual_checkpoint.py --cache "$CACHE" --run "$FIRST/factual_17" --output "$R/factual_replay.json"
python scripts/visualize_four_layer_factual.py --cache "$CACHE" --plots-per-class 6 --output "$R/factual_visual"
```

All paths follow first training runbook. Do not silently swap old/recovered/delta
sources. The visual script exhausts the hash-bound cache, counts known/positive
start and deceleration proxies and saves first examples per split/class. It
plots cached local map, history and logged future (not actual camera images).
The two proxy contracts differ: indexed first sampled displacement partial
sets vs factual complete-window weak motion. Do not combine denominators.
Do not use common_factual holdout to tune model/threshold. Use previous fixed
development set; if further tuning consumes the holdout, reserve a new one.
No regeneration of 90,927 references required. Use prior first-training delta
procedure only for new disjoint training records.

## 3. External rules, ROADWork and real simulator supplements

These are separate review datasets, not automatically admitted to model training.
ROADWork extracted files are supported by existing audit. Use images/masks for
semantic mechanism, not actual legal onset, metric footprint or human awareness.

```bash
python scripts/audit_roadwork.py --root "$ROAD" --samples-per-split 6 --output "$R/roadwork_raw_audit.json" --plot "$R/roadwork_raw_audit.png"
python scripts/export_grouped_roadwork_mechanisms.py --source "$OLD_DATA/roadwork_visual" --groups "$DATA/phase7c_dynamic_management/roadwork_video_groups" --per-group 6 --output "$L/roadwork_mechanisms"
```

Reuse already collected projected rule pairs when available. If none, choose a
small train/dev scene roster from the existing manifest; no common holdout.
The original generator iterates manifest order and `--limit` is a bound on
attempted records, not a balanced split; inspect accepted split counts. For
balanced roster use separate explicit source manifests with both splits and
interleaved record order; manifest validation and source hashes remain intact.
Below is a bounded review example, NOT the final split-balanced training set:

```bash
python scripts/run_rule_response.py --manifest "$EM" --limit 30 --steps 60 --plots --extend-route --prepend-route --strict-route --clock-profile nominal --recipient-policy route_approach_equipped --recipient-probability 0.5 --recipient-seed 7 --visual-range 25 --output "$L/projected_review"
python scripts/export_four_layer_projected.py --source "$L/projected_review/pairs.jsonl" --manifest "$EM" --output "$L/projected_pair_labels"
```

If no source-admitted route is found, retain rejections and select a declared
route roster; never relax strict geometry merely to increase count. The new
adapter validates the exact rerun, A/AA, shared prefix before ego intervention,
actor IDs, source record manifest and clocks; labels external schedule invariance
only for A/B and CAUTIOUS_A/B. NO_EVENT/A is a rule intervention, not invariance.
Early stop produces null/masked motion, not fabricated zero delta. Scheduled
message vs local detection remain distinct. Projected trajectories not full-scene
WOMD truth. Current local test uses synthetic fixture, not raw WOMD replay.

For genuinely new simulator response evidence, first reuse earlier A/AA/B
pairs if available; otherwise a small headless SUMO grid (unseen seeds and gap
values relative to prior 101/103/107 × 3.5/6.5/9.5; no claim of unseen driver law).
Hold out the entire gap 8.0 and seed 127; train-like review 4.5/7.5 with 109/117.
Actual admission depends on replay and adequate response variation, not seed count.

```bash
mkdir -p "$L/sumo"
for seed in 109 117; do
  for gap in 4.5 7.5; do
    python scripts/probe_sumo_queue_intervention.py --seed "$seed" --net-gap "$gap" --steps 160 --settle-steps 20 --delay 15 --extra 30 --output "$L/sumo/train_${seed}_${gap}" || exit 1
  done
done
python scripts/probe_sumo_queue_intervention.py --seed 127 --net-gap 8.0 --steps 160 --settle-steps 20 --delay 15 --extra 30 --output "$L/sumo/dev_127_8.0"
python scripts/audit_sumo_pair_evidence.py --source "$L/sumo"/train_* --output "$L/sumo_train_review"
python scripts/audit_sumo_pair_evidence.py --source "$L/sumo"/dev_* --output "$L/sumo_dev_review"
```

No neural training on these new simulator rows until actor time grids,
source-group identity, prehistory and condition onset are audited. The existing
SUMO review records sampled movement/occupancy; no message-awareness or formal
margin from this straight-road experiment. No event-invariance label unless a
common external event is separately logged. For real signal/controller response,
reuse `probe_sumo_alternating.py` / A71–A74 source-replay scripts, do not treat the
queue-release probe as a real signal-change experiment.

Waymax optional diagnostic: choose a known training TF Example shard, record
identity and verify scene IDs against the existing Scenario roster before any
training. This existing route-conditioned IDM adapter uses privileged future
route and logged ego in arm A, so it remains review-only. Skip if TF Example
files not installed; do not download a duplicate dataset just for this probe.

```bash
TFROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/tf_example/training
find "$TFROOT" -type f | head -5
# Set TF to one of the inspected training shard paths before running:
# python scripts/waymax_idm_pairs.py --tf-example-file "$TF" --max-scenarios 5 --steps 30 --output "$R/waymax_review.json"
```

CARLA optional, separate P0 and Observation evidence. Start your usual headless
server, ensure isolated Town06_Opt and exclusive ticking. Do not claim physical
execution, actor awareness, guaranteed sensor detection from semantic pixel hits.

```bash
python scripts/probe_carla_semantic_visibility.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --steps 8 --paired-raw --confirm-isolated-world --confirm-exclusive-tick --output "$R/carla_visibility"
python scripts/audit_semantic_visibility.py --source "$R/carla_visibility" --output "$R/carla_visibility_audit.json"
```

## 4. Mathematical Teacher — one shared evidence source

The server task label bytes match the prefix model; the archived local code ZIP
certificate bytes differ from the uploaded server training certificate hash.
Use the original server path, NOT docs/evidence local copy. No change to the
Native integration resolution or hard support. `audit_task_head_scores` verifies
checkpoint scores but is not independent certificate replay; original Native
`train_curve_task_heads` regenerates/reverifies the same finite class if desired.

```bash
CERT="$ORIG/curved_teacher/certificates.json"
sha256sum "$CERT" "$FIRST/scoped/task/labels.jsonl"
python scripts/audit_task_head_scores.py --task-dir "$FIRST/scoped/task" --certificates "$CERT" --output "$R/task_scores"
# Optional independent finite certificate replay in a NEW directory, if Native is available:
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
# python scripts/train_curve_task_heads.py --certificates "$CERT" --output "$R/task_replay" --epochs 120
```

Viability = certified finite candidate / proved scoped negative / UNKNOWN.
Prefix union is not arbitrary continuous viability. Margin components keep units
and masks, learned predictions cannot authorize safety. Deadline known fixed
candidate decision and observation separation are not general D_defer. Do not
fill null general deferral or unproved physical margins. For new Teacher choose
common-prefix finite task families with refine-only, expand-only, unresolved,
late/never separator and resource return cases; reuse the resulting evidence in
all three heads and SC-critical, not four duplicate datasets. This release does
not synthesize those new continuous Teacher families.

## 5. Regression and reporting

```bash
python -m pytest -q tests/test_phase7c_four_layer.py tests/test_phase7c_task_information.py tests/test_common_factual_feature_contract.py tests/test_learning_pilot.py tests/test_supervision_unrolled.py tests/test_supervision_finalization.py tests/test_incident_response.py
# Optional full Native-dependent regression when the original library is configured:
# REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

Upload `fit/{summary.json,weights.pt,*.png}`, response label summary, `censor.json`,
`inventory/`, numerical audit summaries, selected factual and ROADWork plots,
projected label summary/selected source pairs and simulator audit summaries. Do
not upload raw WOMD or all generated tensor files. Keep all permissions false
for review data; do not copy new weights onto production checkpoint paths.
