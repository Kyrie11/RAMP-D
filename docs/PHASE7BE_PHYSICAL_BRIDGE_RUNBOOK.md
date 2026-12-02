# Phase 7BE server runbook (review only)

Use a new empty checkout; preserve all previous reports and data. New output paths only. These experiments do not authorize default weight promotion or full WOMD production.

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_physical_bridge
mkdir "$NEW"
unzip -q RAMP-D_Phase7BE_physical_bridge.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7be_physical_bridge"
PREV="$ROOT/reports/phase7bd_world_roles"
OLD="$ROOT/reports/phase7bc_staged"
BASE="$ROOT/reports/phase7bc_relation/factual_external/manifest.json"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7bc_response_path_v3
SAMPLE="$DATA/sample20_clock_v1"
mkdir "$R"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

Expected full Learning 212 passed, 5 Native-dependent deselected.

## A. New raw leader audit on existing labels
```bash
python scripts/replay_response_sample_raw.py --manifest "$BASE" --sample-dir "$SAMPLE" --stride 10 --output "$R/raw_leader_audit.json"
```
Expected same 240 anchors/5672 rows/214582 contacts for identical labels, plus leader_samples_checked and any boundary-sensitive counts. Mismatch or missing required input stops review; do not change tolerance to force pass. Return actual SAMPLE separately (JSONL, PNG and summary); old report alone is not enough for image review.

## B. Independent reproduction of physical and weak-selection diagnostics
```bash
python scripts/probe_physical_response_proposal.py --weights-dir "$PREV/v3_protected" --beam 12 --output "$R/beam"
python scripts/probe_physical_response_proposal.py --weights-dir "$PREV/v3_protected" --particles 96 --output "$R/particles"
python scripts/probe_persistent_world_paths.py --weights-dir "$PREV/v3_protected" --output "$R/persistent"
python scripts/probe_weak_critical_selection.py --epochs 20 --output "$R/weak_critical"
python scripts/audit_planning_evidence_reuse.py --task-dir "$OLD/task_heads" --report "$OLD/lazy_search/summary.json" --certificates "$OLD/curve_branch/certificates.json" --output "$R/planning_reuse"
```
The first two are **expected negative diagnostic results**, not a performance gate. Do not normalize the remaining represented mass. Exact hashes in the included summary should match the previous checkpoints. Particle trajectories and numeric results may vary slightly by runtime. Persistent paths are compatibility scores only, not full REA worlds; sampled conflicts are not discarded. Weak experiment is a finite game, not Native replay. Compare structural, membership, weak and hybrid results; no automatic promotion.

## C. Bounded expansion after A succeeds and sample review
```bash
python scripts/export_response_contract_sample.py --manifest "$BASE" --scenes-per-split 150 --stride 10 --output "$DATA/sample150_bridge_review"
python scripts/verify_response_contract_sample.py --sample-dir "$DATA/sample150_bridge_review" --output "$R/sample150_contract.json"
python scripts/replay_response_sample_raw.py --manifest "$BASE" --sample-dir "$DATA/sample150_bridge_review" --stride 10 --output "$R/sample150_raw.json"
```
This is a larger review cohort of the existing manifest, not a fresh dev set. Check every new raw audit and sample coverage before running the optional diagnostic below. Row cap default 60000; use max-scenes-per-split to restrict without splitting scenarios. Start with 50+50 for runtime; raise only after checking. No requirement that protected model wins.
```bash
python scripts/audit_response_path.py --labels "$DATA/sample150_bridge_review/response_v3.jsonl" --summary "$DATA/sample150_bridge_review/summary.json" --output "$R/v3_50_review" --epochs 8 --max-scenes-per-split 50 --protected-history
```
New paired Brier delta bounds, Support NLL, subgroup AP and scene bootstrap are diagnostic. A negative upper bound shows improvement under all allowed binary completions on that cohort, not unbiased calibration or independent test. No full-label promotion. Before fresh manifest expansion list ALL historical manifests and use `scripts/audit_manifest_lineage.py --candidate NEW_MANIFEST --historical-manifest OLD_MANIFEST [--historical-manifest ANOTHER ...] --output ...`. Do not treat exact-record audit as parent-log independence. Actual 2000/1000 expansion and all eight full labels remain gated.

## D. Native regression (before any formal integration)
```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
No skips. Return report ZIP and separate sample review archive, including actual response_v3.jsonl, geometry_review.jsonl, clock_review.jsonl, summary.json, samples/*.json/png. For 150 sample if large, return at minimum summary, raw audit, full samples/, and a hash-bound representative subset; full original 20 sample strongly requested. No need to upload full WOMD.
