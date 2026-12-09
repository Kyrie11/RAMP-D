# Phase7C — model-independent production runbook

Do not overwrite scoped_v3. Use the new release in a clean worktree, verify integrity. This is **configured-roster production**, not a final all-paper-label release. No training or planner changes.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
ORIG="$DATA/phase7c_first_training"
PREV="$ROOT/reports/phase7c_robust_bridge"
R="$ROOT/reports/phase7c_model_independent"
D="$DATA/phase7c_model_independent"
mkdir -p "$R" "$D"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
python scripts/verify_release.py
```

## 1. Validate new source mechanisms separately before expanding

Existing frozen data do not need regeneration to check semantics:

```bash
python scripts/audit_independent_label_links.py --root "$DATA/final/scoped_v3" --output "$R/links.json"
python scripts/audit_portable_scoped.py --root "$DATA/final/scoped_v3" --output "$R/portable_v3.json"
```

New exact declaration-only labels (already produced locally):

```bash
python scripts/export_declared_mechanism_views.py --output "$D/declared_mechanisms"
```

Native certificate component exporter (must run on server, not previously validated here):

```bash
CERT="$ORIG/curved_teacher/certificates.json"
python scripts/export_native_task_components.py --certificates "$CERT" \
  --expected-sha256 a0368a4d361c1b91bef5780d0c73c64a453e8401b3e9e6b948a7235887d9c783 \
  --output "$D/native_task_components"
```

Expect 162 candidates, 54 banks, general_deferral_labels=0; new component counts require actual replay. On failure preserve exact traceback; do not substitute certificate or clip negative bounds.

Projected profile sweep pilot (all five frozen profiles plus short late-receipt 30-tick view; same source world, not independent new real observations):

```bash
EM="$DATA/phase7c_closed_loop/manifest_2000_1000.json"
python scripts/generate_projected_roster.py --manifest "$EM" --limit-per-split 30 --output "$D/projected_pilot"
python scripts/export_four_layer_projected.py --source "$D/projected_pilot/pairs.jsonl" --manifest "$EM" --output "$D/projected_pilot_views"
```

Expected 360 attempted scene/profile combinations if 30 per split; accepted counts and right-censored clocks depend on real route/actor admission. Audit the rejection ledger; missing or rejected records are not negatives. No real counterfactual truth. Omit --limit-per-split for full frozen manifest; the unified runner does this by default. Pilot exercises source geometry before the full sweep.

## 2. Capture new actual simulator sources

SUMO pilots (existing capture protocol and actual dimensions, separate seed and route configurations):

```bash
for spec in 'turn 401 20 30' 'turn 409 27 40' 'merge 421 22 30' 'merge 433 29 50'; do
  read -r mode seed distance extra <<< "$spec"
  python scripts/probe_sumo_crossing_intervention.py --variant "$mode" --seed "$seed" --distance "$distance" --steps 200 --delay 0 --extra "$extra" --output "$D/${mode}_${seed}" || exit 1
done
python scripts/export_sumo_crossing_views.py --train "$D/turn_401" "$D/merge_421" --dev "$D/turn_409" "$D/merge_433" --retain-footprints --output "$D/junction_pilot_views"
```

No guarantee that these configurations create reentry, sufficient yielding, or nonzero intervention effects. Inspect actual A/AA/B geometry, collisions, heading and entry/exit/reentry; rejection is recorded as capture failure, not a negative label. Extend explicit roster only after review. Keep existing perpendicular roots in unified config.

CARLA (exclusive isolated Town06_Opt, existing 0.9.16 contract; target transform is scripted, physics disabled; not a driver behavior or detector benchmark):

```bash
for mode in approach depart; do
  python scripts/probe_carla_semantic_visibility.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --steps 20 --paired-raw --motion-profile "$mode" --confirm-isolated-world --confirm-exclusive-tick --output "$D/ray_${mode}" || exit 1
done
python scripts/export_dynamic_ray_views.py --source "$D/ray_approach" "$D/ray_depart" --output "$D/dynamic_ray_views"
```

Preserve both raw channels, exact aligned times, transforms, offline bounding boxes and A/AA/B geometry. Zero semantic returns remain unknown as detection, occlusion, awareness, free-space. These two scripted profiles at one site are not independent real traffic families; further scene/occluder coverage needed.

## 3. One-entry production of configured roster

```bash
cp configs/model_independent_production.example.json "$R/production.json"
```

Review paths in JSON. It assumes earlier server locations in the example, current original certificate hash, and existing 3 perpendicular roots. After the new capture pilots pass, append their paths to crossing_train / crossing_dev, and set `dynamic_sources` to the two successful capture roots. No auto-glob or silent omission. Default projected_mode=roster (all 3,000 frozen scenes, six views per scene = 18,000 attempts). For only regenerating the old projected source explicitly set projected_mode=existing and projected_source to the exact previous pairs.jsonl; this does NOT expand coverage. For limited end-to-end pilot set projected_limit_per_split; remove it for complete configured roster.

```bash
python scripts/produce_model_independent_labels.py --config "$R/production.json" --check
python scripts/produce_model_independent_labels.py --config "$R/production.json" --output "$DATA/final/model_independent_v1"
```

Preflight does not check Native backend availability; actual native replay is first. The producer writes a temporary sibling directory, builds the catalog, replays all configured sources, joins raw and cached targets, audits the projected ledger, and only publishes when successful. A failed run leaves no final directory (temporary staging removed; retain terminal log). It regenerates the configured source views rather than reusing previous label bytes; no source data are downloaded, no simulator is started, no new ordinary WOMD training scale. Old task_banks remain in scoped_v3; new native_task_components replaces the archived task bank within the new catalog. Geometry source is referenced, not copied. `release_receipt.json`, `catalog.json`, `quality.json`, `links.json`, `production_config.json`, and in roster mode `projected_source/admission.jsonl` are key outputs. `all_model_independent_labels_complete=false` is intentional. Do not call this a full-paper training release or an authorization.

Full all-label release still requires actual new mechanism captures, dynamic observation evidence, independent general continuous same-prefix viability/deferral and remaining paper-domain coverage. No hard awareness label. No probability-based support deletion. Upload receipts and pilot summaries plus failing traces, not duplicate historical weights.
