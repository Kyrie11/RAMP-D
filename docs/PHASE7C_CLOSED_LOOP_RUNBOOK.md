# Phase 7C — Closed-loop integration / training readiness

## Scope and deployment

Do not overwrite the previous release or original WOMD. This release is a limited integration and diagnostic improvement, not a physical safety authorization or completed eight-head training release. Native source and base model weights are unchanged. Prior archives should remain intact. Calibration is exclusively an isolated CARLA experiment; stop on cleanup, setup, or measurement errors. No new disturbance bound is authorized.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_closed_loop
PREV="$ROOT/reports/phase7c_robust_bridge"
LAST="$ROOT/reports/phase7c_execution_readiness"
R="$ROOT/reports/phase7c_closed_loop"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_closed_loop
mkdir "$NEW"
unzip -q RAMP-D_phase7c_closed_loop.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
mkdir -p "$R" "$DATA"
export PYTHONPATH="$NEW/python"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_phase7c_closed_loop.py tests/test_phase7c_execution_readiness.py tests/test_phase7c_robust_bridge.py tests/test_phase7c_state_search.py tests/test_phase7c_task_execution.py tests/test_phase7c_execution_bridge.py tests/test_phase7c_warmup.py | tee "$R/targeted.log"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

Local actual: 52 targeted passed with uploaded Native library, 317 Learning passed, 15 deselected. These overlap. Verify the shared library really exists and corresponds to the unchanged source; never count skip as pass. New Native C++ compilation was not done here.

## P0 — Actuator response calibration, no planning execution

The two stable-warmup arms both moved, but each had exactly one failing projected actuator sample. Keep the original traces. Do not enlarge `DIST`. New short empirical profiles use the same Tesla model, map and controller settings, a 0.1 s clock, a fresh isolated empty asynchronous CARLA 0.9.16 world, stable warmup and forward gear. `hold/rise/fall` are four speed setpoints, with rate 0/+0.25/-0.25 m/s² relative to actual warmup speed. This is not a certified acceleration command. Spawn at 10 m to leave room. Before each profile sample, check the proxy domain and headroom; stop on any domain/gear issue. No plan or certificate is issued, no actual resource-crossing experiment is authorized. Repeated runs at this same site measure only local variation, not generalization or bounds.

```bash
common=(--host 127.0.0.1 --port 2000 --expected-map Town06_Opt --experimental-ackermann --ackermann-warmup --ackermann-prime-drive --ackermann-accel-limit 1.0 --warmup-settle --warmup-max-ticks 80 --warmup-spawn-distance 10.0 --confirm-isolated-world --confirm-exclusive-tick)
for rep in 1 2 3; do
  for profile in hold rise fall; do
    out="$R/cal_${profile}_${rep}"
    rc=0
    python scripts/probe_carla_planner_actuation.py "${common[@]}" --calibration-profile "$profile" --output "$out" || rc=$?
    echo "$profile/$rep exit=$rc" | tee -a "$R/calibration_exits.log"
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 3 ]; then echo 'unexpected setup/cleanup error: stop'; break 2; fi
    python scripts/audit_actuator_conformance.py --source "$out" --output "${out}_warmup_audit.json" || break 2
    if python -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(not s["status"].startswith("CALIBRATION_"))' "$out/summary.json"; then
      python scripts/audit_ackermann_calibration.py --source "$out" --output "${out}_audit.json" || break 2
    fi
  done
done
```

New planner-probe nonconformance returns code 3, not a success exit. Warmup-only failure is retained. Even successful profile collection means empirical samples only. Next collect more profiles/initial speeds, varying road/vehicle context with independently defined calibration vs held-out validation splits; only then propose a model contract. FD acceleration remains an interval-average proxy, not measured instantaneous state. Do not convert observed max residual into a deterministic disturbance bound. Physical authorization remains false.

## P1 — history-conditioned re-entry and physical diagnostics

```bash
python scripts/audit_rolling_reentry.py --source "$PREV/sampled_review" --output "$R/rolling_reentry.json"
```

Expected from old 48 sampled sequences: 3 s risk-set windows 2443, positives 52 (two independent events, not 52). The new ResourceHistory uses exact nominal time, explicit unknown for missing sample, and immutable actor/resource/context identity. It is not yet the live perception-to-resource event manager. An event-free horizon is not permanent clearance. No long-horizon learned re-entry improvement has been demonstrated.

Optional physics diagnosis if the existing exact base-cache/base-run and `stale_manifest.json` are available. It reruns a scoped training pilot, not needed for all experiments. Compare observed heading/speed change groups, CV, CA, oracle-current-CV (offline only), model and adapter; the reported sums must be divided by their own actor/knot denominators. The groups overlap. Do not feed the retrospective current truth into online inputs.

```bash
: "${BASE_CACHE:?matching original factual cache}"
: "${BASE_RUN:?matching original factual run}"
: "${STALE_MANIFEST:?exact manifest used in previous 3-seed pilot}"
python scripts/train_stale_adapter.py --manifest "$STALE_MANIFEST" --base-cache "$BASE_CACHE" --base-run "$BASE_RUN" --epochs 3 --batch-size 2 --train-cap 500 --validation-cap 300 --seed 7 --diagnose-physics --output "$R/stale_physics_7"
```

No new base-network unfreezing. Long gaps still require independent allowed state support. A controlled factual roster does not prove complete online perception.

## P2 — derived labels

Set `DERIVED` to the actual directory containing the uploaded derived_review's three jsonl files and summary.json. `DERIVED_MANIFEST` must be the exact original raw manifest (same SHA-256 as summary `raw_source_sha256`), not a reconstructed file. `scikit-learn` and Shapely are used for the diagnostic audit.

```bash
: "${DERIVED:?existing derived_review directory}"
: "${DERIVED_MANIFEST:?exact manifest used for derived_review}"
python scripts/audit_derived_review.py --source "$DERIVED" --output "$R/derived_audit.json"
python scripts/replay_derived_sample.py --source "$DERIVED" --manifest "$DERIVED_MANIFEST" --samples 30 --output "$R/raw_sample_replay.json"
```

Byte/semantic audit is not a raw geometry replay. The new raw sample regeneration checks the same computation against actual original records; independent geometric oracle and visualization still required for final label release. `raw_queue_context` is the historical v1 queue association proxy; prefer v2 `response_evidence` for projected gaps and censoring. The `known` field of first-hit support means informative, not necessarily a determinate binary outcome. Never make ambiguous cases negative. Recorded signals are not received messages. All actual future fields remain offline targets. 767/800 scenes have at least one track invalid at cutoff but valid later; this is not necessarily a new actor physically born, and proves current roster cannot be assumed complete.

After passing the sample replay and checking split identities (including parent log if available), enlarge the audited manifest using existing tools. Do not blindly combine all historical validation scenes with training. Example 2000/1000 pilot only if base train count <=2000 and excluded validation identities are complete:

```bash
SCENARIO=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
python scripts/build_response_manifest.py --base-manifest "$DERIVED_MANIFEST" --scenario-root "$SCENARIO" --train-limit 2000 --validation-limit 1000 --max-shards 40 --output "$DATA/manifest_2000_1000.json"
python scripts/export_derived_supervision.py --manifest "$DATA/manifest_2000_1000.json" --all-raw --queue-context --output "$DATA/derived_2000_1000"
python scripts/audit_derived_review.py --source "$DATA/derived_2000_1000" --output "$R/derived_2000_1000_audit.json"
python scripts/replay_derived_sample.py --source "$DATA/derived_2000_1000" --manifest "$DATA/manifest_2000_1000.json" --samples 30 --output "$R/raw_sample_2000_1000.json"
python scripts/export_response_evidence.py --manifest "$DATA/manifest_2000_1000.json" --rolling-stride 10 --output "$DATA/response_v2_review"
```

### Geometry admission update (existing commands unchanged)

The raw derived and response exporters now share an explicit strict WOMD XY scene admission policy. A degenerate XY feature, incomplete parsed map, or invalid/zero-area polygon rejects the **whole scene** for these two offline products, with the original manifest row and diagnostic reason recorded in `summary.json` under `geometry_admission.rejected`. Do not delete a feature, repair its polygon, fabricate a negative contact label, change the original manifest, or mix split identities. Other parsing, source-hash, identity and label errors still stop the run. This conservative policy may reduce usable scene counts; it is not evidence of full physical map coverage or permission to train all eight heads. `raw_all_requested_records_accounted` indicates traversal/accounting, whereas `raw_all_manifest_records` and `raw_all_selected_records` require actual label coverage without rejections. The sample replay uses the original manifest, checks the admitted roster and replays all declared geometry rejections; the response exporter independently applies the same admission policy. Compare both summaries' geometry admission receipts before using the outputs together. A successful audit alone is not a raw replay or continuous certificate.

The CPU lane-association broad phase only excludes clearly distant lane bounding boxes, using a generous padding and retaining original exact projection, heading threshold, tie order, and digest computation. No CUDA or reduced-precision geometry is enabled. The `--check-direct-geometry` option of the existing replay script is recommended for new data. Use fresh output directories and preserve prior failure evidence.

For larger manifests use optional whole-shard partitioning; each partition writes an independent receipt, no shared output file. All `--partition-index` values from 0 to count-1 must complete. Partition count must not exceed eligible shard count. Do not concatenate across overlapping runs or claim global roster coverage until each partition is reconciled against the same manifest. Example `--partition-count 4 --partition-index 0` ... 3. `--raw-split training` now avoids decoding unselected validation records. Prepared polygon and strict AABB disjoint rejection preserve sampled contact semantics, including touching. Re-run exact raw sample regeneration before large export. All labels remain scoped; no eight-head all-domain release yet.

## P3 — budget, branch roles and reuse

```bash
python scripts/audit_sc_branch_impact.py --source "$LAST/search_recheck" --output "$R/sc_branch_impact.json"
python scripts/probe_inherited_execution.py --output "$R/inherited_execution.json"
python scripts/probe_budgeted_tube_refinement.py --source "$PREV/tube_refine" --output "$R/budgeted_refinement" --budgets 0 0.1 1 5 20 --proposal-min-seconds 2 --verification-reserve-seconds 2
```

Use same machine and repeated runs for timing comparisons. New local budget checks only tested 0.1/1 s; 20 s success with new admission has NOT been re-established. New admission thresholds are heuristic and require server evaluation; if they reduce large-budget success, adjust schedule or reserve after profiling, never remove full verification. No hard cancellation or WCET claim. The inheritance pilot is the unchanged declared task: it does not establish real-world support transfers. Retain full context/state/history binding and compare completion; inherited policies are not newly certified solves. If context/support changes, revalidate or return UNKNOWN. `--prefer-inherited` is optional for the isolated fixed CARLA probe, not recommended until actuator mismatch is characterized. Full real-time remains pending (local max tail manager latency 0.584 s).

## Return evidence

Upload new `$R` logs, JSON audits and budget rows, calibration traces/summaries, raw sample replay results, and actual derived expansion summary. For complete next integration, provide original source CARLA/SUMO `state_logs.json`, message/event/visibility/paired intervention logs and exact reference task bindings, corresponding base/persistent/feedback weights plus training reports, and independent validation identities. Keep simulator failures and rejected scenes. Full joint training and real-world safety certification remain blocked by source/contract gaps.
