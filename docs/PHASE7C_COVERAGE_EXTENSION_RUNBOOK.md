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

## 4. CARLA new sites and blocker offsets (V2 repair)

Use the new release in an isolated checkout; do not overwrite the existing production directory. Start the isolated CARLA 0.9.16 Town06_Opt server, idle asynchronous world, no other actors/sensors/controllers/ticker. Do not rerun completed SUMO/Teacher/report steps solely for this repair.

```bash
# New paths; old survey and captures remain untouched.
STAMP=$(date +%Y%m%d_%H%M%S)
RR="$R/ray_v2_$STAMP"
DD="$D/ray_v2_$STAMP"
mkdir -p "$RR"
python scripts/survey_dynamic_ray_sites.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --output "$RR/ray_sites.json"
```

The terminal prints each road ID and actual eligible IDX. Six road groups does **not** mean IDX=6. The V2 survey runs the same original 110m/start projection gate and exact 20-step target/blocker query for all six configurations. The number of eligible groups may decrease. Eligibility is geometry preflight only, not actor spawn clearance or visibility proof.

Select 4 training and 2 validation sites, one per distinct road group, after inspecting site coordinates and BEFORE reading sensor returns. If fewer separated sites are available, select a smaller pilot (at least one each) and report the shortfall. Default 50m planar start separation is a pilot leakage-screen heuristic, not an independence proof, and not a physical safety tolerance. Review corridor overlap/map context; do not lower the gate to force a full roster. A single-map pilot is not a map-holdout evaluation. The following interactive inputs accept actual whitespace-separated indices, not road IDs or counts:

```bash
read -r -a TRAIN_IDX -p 'Actual training spawn indices: '
read -r -a VAL_IDX -p 'Actual validation spawn indices: '
python scripts/produce_dynamic_ray_coverage.py plan --survey "$RR/ray_sites.json" --training "${TRAIN_IDX[@]}" --validation "${VAL_IDX[@]}" --min-site-separation-m 50 --output "$RR/ray_roster.json"
cat "$RR/ray_roster.json"
```

Only after reviewing the frozen roster run the complete capture matrix (2 profiles x 3 offsets per site). The command is sequential; no other CARLA clients may mutate/tick this world. Capture preflight binds the map OpenDRIVE hash, server version, original survey SHA, exact spawn identity and planned poses. A failed configuration is not retried, substituted, or filtered by returns. If cleanup or a capture summary is missing after directory creation, the remaining configurations are recorded as not attempted and collection halts. Ordinary failures are retained and the driver continues. It exports only strict raw/snapshot-replayed successful captures and reports any shortfall with a nonzero exit. On interruption the attempts/admission ledgers identify unfinished cases; do not reuse that output directory.

```bash
python scripts/produce_dynamic_ray_coverage.py execute --survey "$RR/ray_sites.json" --roster "$RR/ray_roster.json" --host 127.0.0.1 --port 2000 --confirm-isolated-world --confirm-exclusive-tick --output "$DD"
# Inspect even if the preceding command returns 4; never hide the failure status.
cat "$DD/coverage.json"
```

Optional one-site debug command (use a NEW output path; never insert a post-selection debug result into a frozen roster):

```bash
read -r -p 'Actual eligible spawn index: ' IDX
python scripts/probe_carla_semantic_visibility.py --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --steps 20 --paired-raw --motion-profile approach --spawn-index "$IDX" --site-survey "$RR/ray_sites.json" --blocker-distance-m 9 --blocker-offset-m 0 --confirm-isolated-world --confirm-exclusive-tick --output "$D/ray_debug_${IDX}_$STAMP"
```

No manual glob export is needed after the driver. When at least one capture passes strict replay, the driver writes `dynamic_expanded_views/rows.jsonl` and its summary, plus `dynamic_expanded_stats.json`. `family_split_manifest.json` binds source/family/site to the frozen review split; it is not an admission grant and the legacy row schema is unchanged. `coverage.json` contains by-condition A/AA/B counts, positive reduction versus baselines, B zero returns and B hit state transitions, A/AA byte/count agreement and C1/C2/C3/C4 status. A reduced positive return is a diagnostic, not a proven partial occlusion target. Zero returns stay numeric counts with `target_positive_hit=null`; no detector/occlusion/free-space/awareness negatives. C3/C4 not evaluated.

Generate portable samples and a plot only if the strict export exists:

```bash
python - "$DD" "$RR" <<'PYCODE'
import sys
from pathlib import Path
from report_model_independent_release import sample_file,plot_sample,dump
D,R=map(Path,sys.argv[1:]);out=D/'dynamic_expanded_views'
if not (out/'rows.jsonl').is_file():
    raise SystemExit('No admitted strict views; inspect admission and logs.')
samples,info=sample_file(out/'rows.jsonl','dynamic_ray',2,7,2*1024*1024)
dump(R/'dynamic_sample_counts.json',info)
with (R/'dynamic_selected.jsonl').open('xb') as f:
    for _,_,line in samples:f.write(line)
plot_sample(R,'dynamic_ray','rows.jsonl',samples)
PYCODE
```

Portable evidence bundle (no raw sensor bytes; keep original capture directories on server):

```bash
python - "$DD" "$RR" <<'PYCODE'
from pathlib import Path
import sys,tarfile
D,R=map(Path,sys.argv[1:]); p=R/'ray_review.tar.gz'
with tarfile.open(p,'x:gz') as t:
    for n in ('survey.json','roster.json','attempts.jsonl','admission.jsonl','coverage.json','family_split_manifest.json','dynamic_expanded_stats.json','dynamic_expanded_views/summary.json'):
        if (D/n).is_file():t.add(D/n,arcname=n)
    for x in sorted(D.glob('ray_*/summary.json')):t.add(x,arcname=str(x.relative_to(D)))
    for x in sorted(D.glob('ray_*.log')):t.add(x,arcname=x.name)
    for x in sorted(R.glob('dynamic_*')):
        if x.is_file():t.add(x,arcname='samples/'+x.name)
print(p)
PYCODE
```

Return `ray_review.tar.gz`, actual failed log(s), and requested original raw bytes only for specific suspicious frames. Do not overwrite `$FINAL`, change `training_allowed`, use `--raw-only` to bypass strict pairing, or infer physical safety from this pilot.

## 5. Reports to return

Upload `release_review.tar.gz`, `preparation_teacher/summary.json` and rows, `native_sensitivity/summary.json` and rows, SUMO roster/admission/stats/sample/image, CARLA site/roster/summary/stats/sample/image. Raw sensor byte subset for suspicious frames only. No need to rerun or re-upload the original whole production. Do not yet run final joint training or overwrite the current release. P2 needs broader independent continuous trajectories and restricted-policy proofs, actual public input and matched training consumers, learning and planning validation.
