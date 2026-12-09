# Phase7C qualification — reuse before derivation (V3)

This is a diagnostic extension to exact V2 (1107 manifest entries). It changes no existing label definition, source permission, model checkpoint or verifier. New output directories only. Do not re-run successful SUMO captures, WOMD projection, exact teachers, or old training merely to obtain fresh timestamps. The final release remains unchanged. C1/C2 are scoped evidence; C3/C4 are actual model/planner tests, not code tests. No training grant.

## 0. Deployment
Unzip the V3 package into a NEW empty directory. Keep the old code, reports, data and native build. Use the original reports root for all previously produced models.

```bash
conda activate mfrp
OLDROOT=/home/senzeyu2/code/RAMP-D
ROOT=/home/senzeyu2/code/RAMP-D_qualification_v3
cd "$ROOT"
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
FINAL="$DATA/final/model_independent_v1_repaired"
D="$DATA/phase7c_coverage_extension"
R0="$OLDROOT/reports/phase7c_coverage_extension"
Q="$OLDROOT/reports/phase7c_qualification_$(date +%Y%m%d_%H%M%S)"
FIRST="$OLDROOT/reports/phase7c_first_training"
BASE="$FIRST/factual_17"
CACHE="$DATA/phase7c_first_training/factual_2000_1000"
mkdir -p "$Q"
PYTHONPATH=python:scripts pytest -q tests/test_phase7c_qualification.py tests/test_phase7c_ray_site_fix.py tests/test_phase7c_coverage_extension.py tests/test_phase7c_production_repairs.py tests/test_phase7c_model_independent.py tests/test_a62_carla_readiness.py
```
The existing BASE directory must contain its actual `weights.pt` and `training_report.json`; do not substitute unbound weights. If the old reports root is different, set OLDROOT to the actual root. No need to rebuild the native library for the new three diagnostics.

## 1. Complete the already-declared CARLA survey (only new capture now required)
Use the existing uploaded `ray_sites.json` from ray_v2_20261209_180737, or set RR to the exact existing survey directory. 76 eligible indices across five road groups. Selected maximin starts (93.29 m minimum): training 73/345/416; validation 146/367. IDX73 is the old physical site, kept in training. 3/2 sites, not 4/2; report shortfall. Do not use one old site as independent validation. Map/pose hashes and original 110m/50m gates unchanged.

```bash
RR="$R0/ray_v2_20261209_180737"
DD="$D/ray_v3_$(date +%Y%m%d_%H%M%S)"
python scripts/produce_dynamic_ray_coverage.py plan \
  --survey "$RR/ray_sites.json" --training 73 345 416 \
  --validation 146 367 --min-site-separation-m 50 --output "$Q/ray_roster.json"
python scripts/produce_dynamic_ray_coverage.py execute \
  --survey "$RR/ray_sites.json" --roster "$Q/ray_roster.json" \
  --host 127.0.0.1 --port 2000 --confirm-isolated-world --confirm-exclusive-tick --output "$DD"
```
Expected planned 30 configurations, 600 triplets, 1800 frames, not an actual guarantee. CARLA must be idle/asynchronous Town06_Opt with exclusive tick and no other actors. If exit 4 retain failures; inspect cleanup before retry. Copy coverage/admission/family_split_manifest, successful capture summaries and dynamic_expanded_stats. Do not treat zero returns as detection/awareness/occlusion truth. No learning claim until actual geometry and public sensor inputs available; raw semantic IDs are target-side evidence, not online input. Existing declared marked model remains a protocol/survival model; no direct semantic-LiDAR supervision without matching observation contract.

## 2. SUMO: reuse 30 successful captures, not a new simulation
`$D/sumo_views` is the existing exported full footprint-retaining source; contains `pairs.jsonl`, `summary.json`, whose source_roster points to raw captures. The command independently replays the original raw bytes and confirms row identity, topology split. It evaluates the existing base only, no new training. Root same-prefix 1/2/3/6/12/24s coverage and exact denominator; heldout factual windows 3s, CV vs mean and top1; pair delta vs no-effect; 24s receding mean point forecast from generated histories, not a coherent sampled mode. Logged ego future is an explicit offline conditional query, not an online forecast. Simulator state is explicitly ORACLE_STATE_BASELINE. Never use actual non-ego future feedback in long rollout. No use of the old fixed-axis crossing ridge for turning/merge.

```bash
python scripts/audit_sumo_joint_signal.py --source "$D/sumo_views" \
  --fit "$BASE" --output "$Q/sumo_existing_model"
```
If BASE unavailable, omit `--fit` in a different output directory to perform source/horizon audit only (not C3). If source path is different, use the actual existing full view. The transported four pairs are not sufficient to train. Report per topology rather than independent frame statistics. If the root has no effect at 3s, do not fit a 3s response delta as though it were a 24s label. If frozen model fails CV or zero-effect, reuse the existing response rollout/context adapter on train families only, after its exact declared domain and horizon are matched; no arbitrary mode ID pairing. A new rollout adaptation must be evaluated on unused independent test families; it is not implemented in this package. Reentry and responsive turns remain explicit mechanism gaps, not failures of valid zero labels.

## 3. Native: exact existing bound transfer check (no Native rebuild or new traces)
```bash
python scripts/audit_native_transfer_signal.py --source "$R0/native_sensitivity" \
  --release "$FINAL" --banks "$FINAL/native_task_components/banks.jsonl" \
  --output "$Q/native_transfer"
```
Expected 112 rows, 14 original candidates fully linked, 7 families, 84 certified / 28 UNKNOWN. The new audit does not claim new Native re-replay. Local transported 12 sampled banks only linked 4/14 original candidates. Keep server original certificate and its hash; use original task score report if it already exists. Only if missing and the exact old task checkpoint, labels and certificate remain available, use the existing command from PHASE7C_FOUR_LAYER_RUNBOOK.md:

```bash
CERT="$DATA/phase7c_first_training/curved_teacher/certificates.json"
python scripts/audit_task_head_scores.py --task-dir "$FIRST/scoped/task" \
  --certificates "$CERT" --output "$Q/native_old_scores"
```
Do not substitute archived certificate/labels with a different SHA. Old model has only road/collision margin and fixed-candidate/observation-separation outputs; never silently extend them to 15 components/general deferral. Keep exact bound and UNKNOWN; add independent actual motion tubes/strategy banks only for gaps. Reuse one teacher evidence table across heads.

## 4. Preparation diagnostics already executed locally (no server repeat needed)
Results supplied separately. 720 exact rows, 180/60 parent families. Existing finite MLP + same two loss kernels; matched prep features vs zeros. Seeds 7/17/27, 25 epochs. Normalized default vs physically scaled squared deadline term (144) is a diagnostic ablation, not a new default or final fit. Validation used for reporting; do not tune on it further. If you need to reproduce:

```bash
python scripts/audit_preparation_task_signal.py --source "$R0/preparation_teacher" --output "$Q/prep_normalized"
python scripts/audit_preparation_task_signal.py --source "$R0/preparation_teacher" --deadline-scale 144 --output "$Q/prep_seconds"
```
Viability AP improves over prior; deadline absolute MAE does not robustly beat constant baseline; exact solver dominates. Paired variation is learnable. Preserve old exact targets and masks. No reason to generate more same-class rows merely to improve a scalar fit.

## 5. Reuse other existing models/receipts, no repeated training
- WOMD: check existing `phase7c_label_completion/factual17_signals`, `phase7c_label_advancement/paired_frozen` or `paired_cpu` first. Only if the matching frozen report is missing, `python scripts/audit_factual_task_signals.py --cache "$CACHE" --fit "$BASE" --output "$Q/factual_signals"`. `audit_paired_factual_arms.py` accepts exact matching `--cache`, `--fits` and `--output`; see LABEL_ADVANCEMENT_RUNBOOK. Do not retrain base/mode/start or tune on previously exposed holdout. Use actual common checkpoint+cache hashes; evaluate event-specific partial support and Brier bounds, speed/path definitions separate.
- Declared protocol: existing `audit_response_distribution.py` and `audit_response_censor_views.py` results from FOUR_LAYER and LABEL_COMPLETION. Neural profile-age model has not beaten exact structural law; keep existing model and source. No new pairs to simply increase sample count. Exact, interval, right-censored observation and event remain distinct.
- Projected: 12870 comparisons, 715 parents. Keep all valid/masked comparisons; no new projected runs. Existing `train_projected_context.py` is explicitly a subset pilot on official training with internal heldout and complete H+1 sequences. It is NOT the current full official-split projected consumer. A correct consumer must join original cache/source, retain official parent split, apply per-knot mask and distinguish rule-only from ego-only; no label definitions change. The missing full consumer is a blocker (not implemented here). Do not use the old subset as an all-label C3 receipt.
- ROADWork: existing grouped semantics only; no metric geometry, legal onset or human awareness inferred from images. Keep existing templates and source identity. Waymax declared IDM is not real unexecuted action truth.

## 6. C4 and large-scale gate
No new C4 results are provided. Do not repeat the same hard family merely to get another success. Existing `probe_managed_tube_pipeline.py` compares cheap/CV/base/persistent/feedback/SC-work; full-support and fixed budget/actual tasks must match. Freeze a heldout task family roster before scoring, use existing independent certificates/task matrices where available, then test each relevant learned head with same input availability, same candidates/constraints/verifier and budget, plus exact/cheap baseline. Compare false-safe (must be zero within declared replay scope), lawful completion, robust/empirical continuation loss, public options/deadline misses, certification coverage and actual verification/integration work and wall time (including model calls). Record UNKNOWN and failures; learned scores never remove worlds. Existing same-task no-gain is not a C4 PASS. Finite exact teacher and physical independent verifier remain the authority. No blanket final joint-training permission; the existing `supervision_source_policy.py` allows only the factual and declared consumer rights. More broad label derivation may begin only under the explicit scoped producer authorization; C3/C4 must be demonstrated by actual matched consumers/planner experiments for the intended claims. In particular, general continuous deferral, genuine observation likelihood, reentry, responsive turns, projected masked full-consumer and matched C4 remain open.

Return `$Q/sumo_existing_model/{summary.json,pairs.jsonl}`, `$Q/native_transfer/summary.json`, actual CARLA coverage/admission/manifest and selected raw sample summaries, and existing model score receipts only if not already supplied. Do not upload full raw datasets or new duplicate teacher labels. No command writes FINAL.
