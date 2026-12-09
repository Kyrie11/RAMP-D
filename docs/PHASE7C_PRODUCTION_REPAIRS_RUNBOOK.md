# Phase7C production repairs: server runbook

Use the supplied patch against the model-independent release, or unpack the complete new ZIP into a clean directory. Do not overwrite prior captures or published data. No need to retrain FactualJoint.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
python scripts/verify_release.py
git apply --check /tmp/RAMP-D_phase7c_production_repairs.patch
git apply /tmp/RAMP-D_phase7c_production_repairs.patch
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
D="$DATA/phase7c_model_independent"
R="$ROOT/reports/phase7c_model_independent"
PREV="$ROOT/reports/phase7c_robust_bridge"
EM="$DATA/phase7c_closed_loop/manifest_2000_1000.json"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
```

## Recover old raw-only observation evidence (optional; not paired labels)

```bash
python scripts/export_dynamic_ray_views.py --source "$D/ray_approach" "$D/ray_depart" --raw-only --output "$D/dynamic_ray_raw_only"
```

Expected: frames=120; mismatch triplets=16, matching reported geometry=24; snapshot-verified triplets=0. No detection/awareness or paired training labels.

## Re-capture valid dynamic geometry (preferred)

Use idle isolated asynchronous CARLA 0.9.16 with Town06_Opt and exclusive tick, as before. The new capture uses .05 s simulator tick, .1 s recorded sample spacing. Never silently substitute a pose from adjacent ticks. A mismatch stops the capture; inspect the new error. New paths:

```bash
for mode in approach depart; do
  python scripts/probe_carla_semantic_visibility.py \
    --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --steps 20 \
    --paired-raw --motion-profile "$mode" --confirm-isolated-world \
    --confirm-exclusive-tick --output "$D/ray_${mode}_snapshot" || exit 1
done
python scripts/export_dynamic_ray_views.py \
  --source "$D/ray_approach_snapshot" "$D/ray_depart_snapshot" \
  --output "$D/dynamic_ray_snapshot_views"
```

Expected if successful: 120 aligned frames, 40 snapshot-verified triplets, 0 reported pose mismatches. This is not a broad dynamic observation dataset or detection truth. Actual recapture not performed locally.

## Projected failure isolated check

```bash
python scripts/audit_model_independent_round.py \
  --root "$D" --output "$R/round_repaired.json"
```

If using recovered raw-only view, add `--dynamic "$D/dynamic_ray_raw_only"`. This validates the 78-pair pilot and native/junction materialized data. The old full stage was deleted on failure unless separately saved, so don't assume its raw roster still exists.

To avoid recomputing the full raw projected roster on every production attempt, generate it independently (no `--limit-per-split` for full frozen roster):

```bash
python scripts/generate_projected_roster.py \
  --manifest "$EM" --output "$D/projected_full_repaired"
python scripts/export_four_layer_projected.py \
  --source "$D/projected_full_repaired/pairs.jsonl" --manifest "$EM" \
  --output "$D/projected_full_repaired_views"
python scripts/audit_model_independent_round.py \
  --projected-source "$D/projected_full_repaired/pairs.jsonl" \
  --projected-views "$D/projected_full_repaired_views" \
  --output "$R/projected_full_repaired_audit.json"
```

If the full raw roster already exists and has intact ledger/summary, use that directory instead; do not overwrite. For a bounded pilot, retain explicit `projected_limit_per_split=30` and use pilot source; don't call it full. A full run may still expose a different malformed trace; the repaired error includes family/spec/arm/H/n/end/complete.

## Unified production: include actual new sources

Update the original configuration without replacing original three crossing captures. The preferred command below assumes strict snapshot recapture has succeeded. If you intentionally choose raw-only, set `dynamic_raw_only=True` and point to the old raw capture directories, not exported views. It remains incomplete and no paired observation claim is made.

```bash
python - "$R/production.json" "$R/production_repaired.json" "$D" <<'PY'
import json,sys
from pathlib import Path
src,dst,root=map(Path,sys.argv[1:])
c=json.loads(src.read_text())
for k,names in [('crossing_train',('turn_401','merge_421')),('crossing_dev',('turn_409','merge_433'))]:
    c[k]=list(dict.fromkeys(c[k]+[str(root/n) for n in names]))
c['dynamic_sources']=[str(root/'ray_approach_snapshot'),str(root/'ray_depart_snapshot')]
c['dynamic_raw_only']=False
c['projected_mode']='roster_replay'
c['projected_roster_dir']=str(root/'projected_full_repaired')
c.pop('projected_source',None)
c.pop('projected_limit_per_split',None)
with dst.open('x') as f:json.dump(c,f,indent=2)
PY
python scripts/produce_model_independent_labels.py \
  --config "$R/production_repaired.json" --check
python scripts/produce_model_independent_labels.py \
  --config "$R/production_repaired.json" \
  --keep-failed-stage --output "$DATA/final/model_independent_v1_repaired"
```

`--check` checks paths and certificate digest, not simulator semantics. `roster_replay` audits existing ledger against the actual original manifest, copies source roster into staging, rederives labels and checks again. Optional `--keep-failed-stage` preserves diagnostic temporary files marked FAILED_STAGE.json; never treat that directory as published data or resume it blindly. Only successful production publishes final catalog, quality, links and receipt. `all_model_independent_labels_complete` remains false pending coverage/continuous mathematical evidence. No automatic new training permissions.

For source-only troubleshooting without full production, use actual native/crossing/projected/dynamic audit above. The prior model-independent recipe still works with `projected_mode=roster`; now it emits more informative errors. `production.json` uploaded this round omits new turn/merge and dynamic sources, so simply repeating it will not include them.
