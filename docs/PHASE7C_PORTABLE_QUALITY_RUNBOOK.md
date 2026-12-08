# Phase7C portable quality — server runbook

Deploy on old 1051-file release using `git apply --check /tmp/RAMP-D_phase7c_portable_quality.patch`, then `git apply ...` and `python scripts/verify_release.py`. Alternatively unzip new ZIP into a separate directory. No new simulator runs required for existing v2.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
ORIG="$DATA/phase7c_first_training"
CACHE="$ORIG/factual_2000_1000"
OLD="$ROOT/reports/phase7c_label_completion"
PA="$ROOT/reports/phase7c_production_acceptance"
SC="$ROOT/reports/phase7c_scoped_production"
FIRST="$ROOT/reports/phase7c_first_training"
R="$ROOT/reports/phase7c_portable_quality"
V2="$DATA/final/scoped_v2"
V3="$DATA/final/scoped_v3"
IDX="$DATA/phase7c_consolidation/label_index"
CERT="$ORIG/curved_teacher/certificates.json"
SCORE="$ROOT/reports/phase7c_four_layer/task_scores/summary.json"
D="$DATA/phase7c_production_acceptance"
mkdir -p "$R"
```

## 1. Stale failure: original roster has zero fresh records
Already successful fresh result in server archive, use `PA/stale_fresh_manifest.json`. No need to rerun unless desired.
```bash
python scripts/audit_stale_fixed_cohort.py --manifest "$PA/stale_fresh_manifest.json" --cache "$CACHE" --fit "$OLD/base17" --cap 300 --seed 7 --overlap-policy error --output "$R/stale_fixed_fresh_replay"
```
If unavailable, rebuild from original `$STALE_MANIFEST` and any earlier inspected manifests (repeat `--exclude-manifest`), without using previously inspected records as training. Do not reduce cap if zero fresh.
```bash
python scripts/build_stale_eval_manifest.py --cache "$CACHE" --exclude-manifest "$STALE_MANIFEST" --validation-limit 600 --max-shards 30 --output "$R/stale_fresh_manifest.json"
python scripts/audit_stale_fixed_cohort.py --manifest "$R/stale_fresh_manifest.json" --cache "$CACHE" --fit "$OLD/base17" --cap 300 --seed 7 --overlap-policy error --output "$R/stale_fixed_new"
```

## 2. Audit actual v2 export (portable, no external raw source replay)
```bash
python scripts/audit_portable_scoped.py --root "$V2" --fresh-manifest "$PA/stale_fresh_manifest.json" --output "$R/portable_v2.json"
python scripts/audit_materialized_learning_signal.py --root "$V2" --output "$R/learning_v2"
```
Expected crossing exists but unregistered in supplied catalog. The previous v2 stays unchanged.

## 3. Versioned v3: existing data reuse, raw motion for ALL 3000 requested records, enriched crossing capture replay
```bash
# V3 must be a new path; do not overwrite existing data
mkdir "$V3"
for k in factual_views declared_response sumo_views ray_views task_banks finite_task_views; do
  cp -a --reflink=auto "$V2/$k" "$V3/$k" || exit 1
done
python scripts/export_raw_motion_evidence.py --cache "$CACHE" --output "$V3/raw_motion_evidence"
python scripts/export_raw_motion_evidence.py --audit "$V3/raw_motion_evidence" --cache "$CACHE"
python scripts/export_sumo_crossing_views.py --train "$D/crossing/train_211" "$D/crossing/train_223" --dev "$D/crossing/dev_307" --retain-footprints --output "$V3/crossing"
```
Raw motion expected rows 3000, 1702 cache-admitted and 1298 not; full raw actor set differs from cached cropped actors; no auto admission of rejected maps or training. Actual clocks, not reinterpolated. If raw parsing fails, stop and retain error. Crossing re-export requires raw A/AA/B JSON, net/routes files, summary (not only uploaded views). If absent keep old v1 as review-only and do not claim full geometry input replay.

Optional existing projected mechanism (if source raw pair roster and manifest available):
```bash
# Example only, choose exact matching source/manifest; do not invent pairs
python scripts/export_four_layer_projected.py --source "$DATA/phase7c_four_layer/projected_review/pairs.jsonl" --manifest "$DATA/phase7c_closed_loop/manifest_2000_1000.json" --output "$V3/projected_views"
```
Register only if generation and source audit pass. If no existing projected source, prior runbook describes `run_rule_response.py` capture; dynamic sensor and general continuous teacher still need genuine evidence.

## 4. Full catalog including crossing (no rights change)
```bash
python scripts/build_scoped_final_catalog.py --factual "$V3/factual_views" --geometry "$IDX" --declared "$V3/declared_response" --sumo "$V3/sumo_views" --ray "$V3/ray_views" --task "$V3/task_banks" --finite "$V3/finite_task_views" --crossing "$V3/crossing" --raw-motion "$V3/raw_motion_evidence" --output "$V3/catalog.json"
```
Add `--projected "$V3/projected_views"` only if present and replayable, and corresponding arguments below.
```bash
python scripts/audit_scoped_release.py --catalog "$V3/catalog.json" \
 --geometry-raw "$DATA/phase7c_closed_loop/derived_2000_1000" \
 --recovery-raw "$DATA/phase7c_task_readiness/mapfree_rejected" \
 --protocol-source "$ORIG/protocol_h8" --protocol-audit "$ORIG/protocol_h8_audit/summary.json" \
 --sumo-train "$SC/sumo_train_replay" --sumo-dev "$SC/sumo_dev_replay" \
 --ray-source "$ROOT/reports/phase7c_four_layer/carla_visibility" \
 --task-source "$FIRST/scoped/task" --certificates "$CERT" --score-receipt "$SCORE" \
 --output "$R/quality_v3.json"
python scripts/audit_portable_scoped.py --root "$V3" --fresh-manifest "$PA/stale_fresh_manifest.json" --output "$R/portable_v3.json"
```
If projected registered add `--projected-source "$DATA/phase7c_four_layer/projected_review/pairs.jsonl" --projected-manifest "$DATA/phase7c_closed_loop/manifest_2000_1000.json"`. Audit can be expensive: raw factual replay (existing cache) and full raw motion replay (all requested records); distinct targets. Never treat omitted source as full replay. Archive `catalog.json`, all summaries, quality report, `crossing/pairs.jsonl`, raw capture receipts, and relevant raw motion evidence or its sample if too large. Do not promote review-only to full training. Native and general mathematical teachers remain outstanding.
