# RAMP-D 1.0.0.dev0 — staged server acceptance

Use a clean source checkout of the release, keep existing reports. The user executes in `/home/senzeyu2/code/RAMP-D`. Do not pre-create output R; the DAG refuses overwrite. Inputs below are existing absolute paths, not placeholders.

```bash
cd /home/senzeyu2/code/RAMP-D
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
OLD="$ROOT/reports/phase7bc_finalize"
GRID="$ROOT/reports/phase7bc_converge"
C="$ROOT/reports/phase7bc_relation/factual_external"
RUN="$ROOT/reports/local_radial_17"
AD="$ROOT/reports/phase7bc_supervision/start_7/start_time_integrated_average.pt"
PAIRS="$ROOT/reports"
PREV="$ROOT/reports/phase7bc_conditional"
LAST="$ROOT/reports/phase7bc_parallel"
R="$ROOT/reports/phase7bc_staged"
python scripts/verify_release.py
python scripts/run_parallel_acceptance.py --root "$ROOT" --output "$R" --cache "$C" --grid "$GRID" --previous "$PREV" --jobs 2
```

Default includes previous 14 jobs plus queue_conditions, world_coupling, lazy_search, moving_curve, derived_stream, staged8, staged32 (21 total). The raw derived job requires the WOMD paths inside C/manifest.json. Missing raw data blocks only that job. The stage reports are diagnostic, not training authorization. No default weight replacement. `PAIRS=reports` was correct; it is not used by the new jobs. The old five pair files remain untouched.

To avoid repeating old training if the uploaded parallel results are already present, the following new-only commands reuse those actual inputs. Use a NEW output root, or run the default DAG above, not both into the same root.

```bash
R="$ROOT/reports/phase7bc_staged_recheck"
mkdir -p "$R"
export RAMPD_INTERVAL_LIB="$LAST/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$LAST/native_build"
S="$GRID/transition_labels"
CERT="$LAST/curve_branch/certificates.json"
TASK="$LAST/task_heads"
for p in "$S/source_runs.jsonl" "$S/training.jsonl" "$S/validation.jsonl" "$CERT" "$TASK/weights.pt" "$PREV/scoped_world/weights.pt" "$GRID/marked_7/event_direct.pt" "$RAMPD_INTERVAL_LIB"; do test -s "$p" || { echo "Missing: $p" >&2; exit 4; }; done
python scripts/probe_queue_conditions.py --source "$S/source_runs.jsonl" --output "$R/queue_conditions" & p1=$!
python scripts/audit_world_coupling.py --source "$S" --marked "$GRID/marked_7" --output "$R/world_coupling" & p2=$!
wait "$p1"; wait "$p2"
python scripts/probe_lazy_curve_search.py --certificates "$CERT" --task-dir "$TASK" --output "$R/lazy_search"
python scripts/run_moving_curve.py --certificates "$CERT" --output "$R/moving_curve"
for n in 8 32; do
 python scripts/probe_staged_supervision.py --source "$S" --marked "$GRID/marked_7" --world "$PREV/scoped_world" --task-dir "$TASK" --certificates "$CERT" --updates "$n" --output "$R/staged$n"
done
python scripts/export_derived_supervision.py --cache "$C" --manifest "$C/manifest.json" --raw-split validation --limit 50 --queue-context --output "$R/derived_stream"
```

Scale factual derivation only after inspecting source bindings, per-scene validity and signal/queue coverage. This reads ALL records of the existing manifest (not all WOMD):

```bash
python scripts/export_derived_supervision.py --cache "$C" --manifest "$C/manifest.json" --all-raw --queue-context --output "$R/derived_all_manifest"
```

For genuinely full WOMD build independent audited manifests/shards with globally disjoint source IDs and record digests first. Do not remove existing validation exclusions. The exported cached facts and raw logged proxies have different permissions; raw normalized inventory inputs remain review-only. Unknown signal receipt is not negative. Do not use future fields in public feature tensors. Do not use sampled clear as continuous clearance.

## Expected checks
- queue: 432 exact declared runs, holdout 15444 / 894 positive, 144 matched leader-delay pairs; compare empirical age not just neural results.
- coupling: 16128 windows; independent joint incompatibility ~53.45%, separately projected ~2.08%, exact path coupling 0, no hard support reduction.
- lazy_search: positive policy on full support, score-first 2 cells, six executions; budget-one unknown; early D only fixed family, general D null.
- moving_curve: 256 world-slabs, positive road/collision margins, six execution episodes and 768 sampled polygon checks.
- staged8/32: nine trials per budget; all active losses positive denominators/nonzero grads; frozen head exact preservation. Do not demand every metric improves, do not promote guarded checkpoint automatically.
- source/labels and regression: summary JSON and hashes, new learning tests; full Native must still pass without skips. Return DAG summary/logs, all new summary JSON, weights/certs, raw_queue_context.jsonl, and native JUnit. No real simulator claim.
