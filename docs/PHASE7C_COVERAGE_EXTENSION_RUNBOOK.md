# Phase7C coverage extension server runbook

Use a new output directory for each command. Preserve the published model_independent_v1_repaired directory. New candidates and observations are review-only, not final training grants.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
FINAL="$DATA/final/model_independent_v1_repaired"
D="$DATA/phase7c_coverage_extension"
R="$ROOT/reports/phase7c_coverage_extension"
mkdir -p "$R" "$D"
```

## 1. Portable report (first priority)

```bash
python scripts/report_model_independent_release.py --root "$FINAL" --output "$R/release_review" --per-stratum 2 --max-file-mib 2
# Upload this packet, not the full dataset.
tar -czf "$R/release_review.tar.gz" -C "$R" release_review
```

All registered files are hashed and JSONL streamed; samples deterministic by seed/hash and split/mechanism/termination. The per-file budget caps selected JSONL bytes, not the entire packet. Linked raw rows, resolved geometry rows, selected sensor bytes and images are extra bounded evidence. Geometry selected references are dereferenced and source bytes hashed. Dynamic raw samples are three steps per arm per configured source. This is not a fresh full source replay. `--metadata-only` only checks the five top files, not labels. `--bound-source-root` is for offline partial copies organized by source kind; it explicitly records missing kinds.

## 2. Exact bounded-preparation temporal teacher and fixed-tube constraint sensitivity

```bash
python scripts/export_preparation_deferral_views.py --output "$R/preparation_teacher"
PREV="$ROOT/reports/phase7c_robust_bridge"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
python scripts/export_native_constraint_sensitivity.py --source "$FINAL/native_task_components" --release "$FINAL" --certificate "$DATA/phase7c_first_training/curved_teacher/certificates.json" --output "$R/native_sensitivity"
```

Expected preparation 720 rows, 400 viable; expected constraint transfer 112 rows, 84 certified by bound transfer / 28 unknown if original exact certificate replay succeeds. Do not replace the original certificate or interpret UNKNOWN as negative. Both are related views, not independent extra families. No unrestricted continuous Teacher.

## 3. SUMO expanded pilot

```bash
python scripts/produce_sumo_coverage_roster.py --output "$R/sumo_plan"
python scripts/produce_sumo_coverage_roster.py --execute --output "$D/sumo_capture"
cp "$D/sumo_capture/summary.json" "$D/sumo_capture/roster.json" "$D/sumo_capture/admission.jsonl" "$R/"
# Export successful captures only as review data, keep ALL failures in admission ledger.
python - "$D" "$R" <<'PY'
import sys,json
from pathlib import Path
from export_sumo_crossing_views import run
from audit_portable_scoped import crossing_stats
from report_model_independent_release import sample_file,plot_sample,dump
D,R=map(Path,sys.argv[1:]);q=json.loads((D/'sumo_capture/summary.json').read_text());src=q['successes'];out=D/'sumo_views'
run([Path(x) for x in src['training']],[Path(x) for x in src['validation']],out,retain_footprints=True)
dump(R/'sumo_expanded_stats.json',crossing_stats(out));samples,info=sample_file(out/'pairs.jsonl','crossing',2,7,2*1024*1024);dump(R/'sumo_sample_counts.json',info)
with (R/'sumo_selected.jsonl').open('wb') as f:
    for _,_,line in samples:f.write(line)
plot_sample(R,'crossing','pairs.jsonl',samples)
PY
```

If either split has no successful captures, export fails. Investigate all failures; do not choose only large-effect cases. Retain original seven pairs separately; new angle-holdout is for new roster, not retroactive geometry holdout on old 90-degree sources. The new configurations do not guarantee resource reentry or dynamic rule response.

## 4. CARLA new sites and blocker offsets

Start the isolated Town06_Opt server as before; no other actors/sensors/controllers/ticker. Survey in idle asynchronous world:

```bash
python scripts/survey_dynamic_ray_sites.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --output "$R/ray_sites.json"
```

Inspect eligible road groups and select four training and two validation road groups, one site each, before reading return counts. Use spatially distinct sites (different road IDs alone are not proof of independence); if not enough sites, keep pilot smaller and report shortfall or add another map. Save split/site roster JSON in reports. `survey_dynamic_ray_sites.py` supplies actual spawn indices, not a fabricated roster. For each selected site (set `IDX` to actual integer from report):

```bash
for mode in approach depart; do
  for offset in 0 1.25 2.5; do
    python scripts/probe_carla_semantic_visibility.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --steps 20 --paired-raw --motion-profile "$mode" --spawn-index "$IDX" --blocker-distance-m 9 --blocker-offset-m "$offset" --confirm-isolated-world --confirm-exclusive-tick --output "$D/ray_${IDX}_${mode}_${offset}" || exit 1
  done
done
```

Keep failed attempt logs and explicit successful directory roster. After completion, select all successful captures (do not select only positive returns):

```bash
python scripts/export_dynamic_ray_views.py --source "$D"/ray_[0-9]* --output "$D/dynamic_expanded_views"
python - "$D" "$R" <<'PY'
import sys,json
from pathlib import Path
from audit_model_independent_round import dynamic_stats
from report_model_independent_release import sample_file,plot_sample,dump
D,R=map(Path,sys.argv[1:]);out=D/'dynamic_expanded_views';dump(R/'dynamic_expanded_stats.json',dynamic_stats(out));samples,info=sample_file(out/'rows.jsonl','dynamic_ray',2,7,2*1024*1024);dump(R/'dynamic_sample_counts.json',info)
with (R/'dynamic_selected.jsonl').open('wb') as f:
    for _,_,line in samples:f.write(line)
plot_sample(R,'dynamic_ray','rows.jsonl',samples)
PY
```

The glob assumes ALL matching capture directories completed; if any failed, use an explicit successful directory array instead and record all failures. No automatic assignment of CARLA training rights. Upload the survey, predeclared split roster, per-capture summary JSONs, actual failures, expanded stats and selected rows. Keep raw data on server; selected raw bytes from new captures may be requested if necessary. Compare returns across geometry; no hard detection/occlusion/awareness targets from zero returns.

## 5. Reports to return

Upload `release_review.tar.gz`, `preparation_teacher/summary.json` and rows, `native_sensitivity/summary.json` and rows, SUMO roster/admission/stats/sample/image, CARLA site/roster/summary/stats/sample/image. Raw sensor byte subset for suspicious frames only. No need to rerun or re-upload the original whole production. Do not yet run final joint training or overwrite the current release. P2 needs broader independent continuous trajectories and restricted-policy proofs, actual public input and matched training consumers, learning and planning validation.
