# RAMP-D — 1.0.0.dev0

Phase7A factual-learning pilot on the same maintenance baseline derived from A75. This implements a minimal trainable joint-motion model and data contract, not the full paper architecture, a Phase6C exit certificate, a trained production model, or a real-vehicle safety approval.

## Start here

- [Current joint-world convergence and supervision binding](docs/PHASE7BC_CONVERGE.md)

- [Current Phase7A pilot implementation and acceptance](docs/PHASE7A_PILOT.md)
- [Phase7A server commands](docs/PHASE7A_SERVER_RUNBOOK.md)

- [Cleanup and A75 evidence review](docs/CLEAN_RELEASE_REPORT.md)
- [Current Phase6C / Phase7–10 implementation roadmap](docs/PHASE7_TO_10_ROADMAP.md)
- [Module catalog (including scope and historical roles)](docs/MODULE_CATALOG.tsv)
- [Exact migration table](docs/CLEANUP_MIGRATION.json)
- [Head-specific supervision contract](docs/A75_SUPERVISION_CONTRACT.md)
- [Original paper](manuscript/AnonymousSubmission2027.tex), unchanged
- [Historical A75 README](docs/history/README_A75.md), original bytes; historical commands may refer to tools in the separate archive. Other historical docs and gates remain at their existing paths.

## Installation / regression

Unpack this release into a **new empty directory**. Do not overlay it on A75.

```bash
python scripts/verify_release.py
bash scripts/validate_cleanup_regression.sh
# Native gate on a server with MPFR and GMP development headers:
cmake -S . -B build_clean -DCMAKE_BUILD_TYPE=Release
cmake --build build_clean -j 4
export A5_NATIVE_BUILD_DIR="$PWD/build_clean"
export RAMPD_INTERVAL_LIB="$PWD/build_clean/librampd_interval.so"
bash scripts/validate_native_regression.sh
```

The second command is the isolated pure regression, not the Native gate. The last command delegates to the existing A75 conditional gate and preserves its expectations; even a PASS does not establish complete SC. The public package imports lazily: data and learning modules do not require Native. Native numerical operations and certificates still require the actual backend. No numerical fallback is added. The previous proof formats and schema versions are retained.

## Phase7A commands

```bash
bash scripts/validate_learning_pilot.sh
python scripts/prepare_factual_dataset.py --help
python scripts/train_factual.py --help
python scripts/check_rule_overlay.py --help
python scripts/check_cosim_map.py --help
```

## Stable command-line names

| Purpose | CLI (arguments unchanged) |
|---|---|
| Raw WOMD record format | `python scripts/womd_format_probe.py --help` |
| Small WOMD inventory | `python scripts/womd_scenario_inventory.py --help` |
| Factual scoped export | `python scripts/export_factual_labels.py --help` |
| Waymax IDM paired diagnostic | `python scripts/waymax_idm_pairs.py --help` |
| CARLA actor trials | `python scripts/carla_actor_trials.py --help` |
| CARLA repetition audit | `python scripts/carla_campaign.py --help` |
| SUMO logical corridor | `python scripts/sumo_corridor_probe.py --help` |
| SUMO sampled audit/export | `python scripts/sumo_sampled_replay.py --help`, `python scripts/export_sumo_sampled_labels.py --help` |
| ROADWork strict site / visual binding | `python scripts/roadwork_site_split.py --help`, `python scripts/roadwork_bind_split.py --help` |
| ROADWork visual extraction / 511NY normalization | `python scripts/roadwork_visual_pipeline.py --help`, `python scripts/normalize_511ny.py --help` |
| Native multi-actor local proof gate | `python scripts/native_multi_actor_microcase.py --help` (requires Native library) |

Stable name does not mean production-ready. For example `native_multi_actor_screen` is a necessary, conditional screen, `affine_resource_monitor` is scoped to translating rectangles, and `finite_wait_reference` is a finite model oracle. Keep these boundaries in all downstream code.

Legacy `aXX_...` imports for migrated core modules resolve to the same module object through compatibility aliases. Old CLI names delegate to the semantic commands; argument and artifact formats stay the same. Some legacy implementations retain their filenames because historical tests load them directly or they are reference-only. For new code use the names in the module catalog. Restore archived diagnostic scripts only in the original A75 checkout. Do not merge the history ZIP into this release.

## Active engineering boundary

The final planner, complete Native multi-actor SafeTube/Succ/SC integration, synchronized shared-resource incident runs, full split registry, all eight label adapters and learned model remain to be completed. Use log/vector-token inputs for the main planning model. Rendered images are for the observation adapter/robustness evaluation, not a prerequisite for training all eight heads.

## Phase7A follow-up
See [follow-up scope](docs/PHASE7A_FOLLOWUP.md). Fixed query-grid factual features, CV initialization and epoch-zero selection, future-only incident schedule replay, isolated event-clock likelihood. No simulator response or SC authorization.

## Phase7A / 7B response checkpoint
See `docs/PHASE7A_FOLLOWUP.md`. Optional `--objective radial_laplace`, `--selection ade`, fixed-validation training extension, projected longitudinal rule-response diagnostic (`scripts/run_rule_response.py`). No full-scene CF/physical/SC authorization. Same development version; earlier scripts remain compatible.

## Current Phase7AB motion / rule checkpoint

- [Acceptance and actual evidence](docs/PHASE7AB_MOTION_RULE_ACCEPTANCE.md)
- [Server runbook](docs/PHASE7AB_MOTION_RULE_RUNBOOK.md)
- [Optional manuscript evaluation-metric clarifications](docs/metrics_proposed.diff)

Motion-context, residual-gate and query-mode flags are isolated. Formal SC and physical resource labels remain unauthorized.

## Current Phase7AB motion / response checkpoint

- [Acceptance and actual evidence](docs/PHASE7AB_MOTION_RESPONSE_ACCEPTANCE.md)
- [Server runbook](docs/PHASE7AB_MOTION_RESPONSE_RUNBOOK.md)

Optional actor-local history, CV anchor and shared per-mode scorer; independent weak motion and damped CA diagnostics, fresh official development manifest, projected rule sensor/response clocks and 2D sampled ribbon diagnostics. No formal SC or real counterfactual authorization.

## Current Phase7AB factual freeze / shared resource checkpoint

See `docs/PHASE7AB_FACTUAL_FREEZE_ACCEPTANCE.md` and `docs/PHASE7AB_FACTUAL_FREEZE_RUNBOOK.md`.
Factual architecture candidate: motion-context + actor-local history + CV residual + radial Laplace; preserve older flags/checkpoints. New optional scene-level mode-quality auxiliary (default off), extended factual audit, route geometry ledger, versioned report/declared device cohort, projected evidence v2. Executable declared affine 2D shared corridor and separate model-domain Event/Occupancy/Observation head pilot; no real simulator or Native SC claim.

## Current Phase7BC transition / finite-reference checkpoint
See `docs/PHASE7BC_TRANSITION_ACCEPTANCE.md` and `docs/PHASE7BC_TRANSITION_RUNBOOK.md`. Frozen fact model unchanged; optional frozen token probe, source topology check, controlled recipient coverage, full-window transition heads, heterogeneous delayed release and heldout protocol timing, independently cross-checked finite WAIT/GO teacher. No physical simulator or full Native SC authorization.

## Phase7BC relation
All new outputs under `reports/phase7bc_relation/`. See `docs/PHASE7BC_RELATION_RUNBOOK.md` and `docs/PHASE7BC_RELATION_ACCEPTANCE.md`. Frozen factual model preserved; typed public source query pilot, corrected protocol-age baselines, marked transition evidence, source-bound delivery recheck, finite world-criticality and sampled polygon bridge. No real-world or Native SC authorization.

### Phase7BC marked / prefix-causal continuation
Use `reports/phase7bc_marked/` for all new outputs. See `docs/PHASE7BC_MARKED_RUNBOOK.md` and `docs/PHASE7BC_MARKED_ACCEPTANCE.md`. Frozen factual encoder/decoder retained; optional prefix-only residual adapter, static map query, marked transition, geometric progress and declared public-prefix protocol reference. Finite commitment/coalition teacher is offline diagnostic only. No real-world or Native training authorization.

### Task and protocol uncertainty pilots
New reports use `reports/phase7bc_task/`. See `docs/PHASE7BC_TASK_RUNBOOK.md` and `docs/PHASE7BC_TASK_ACCEPTANCE.md`. Frozen factual model retained. Optional mode-conditioned start-time correction, public temporal awareness, independent time/mark heads, declared ACK uncertainty, ID-bound relation inputs, exact restricted temporal task game and partial affine collision margin. No complete Native SC or real-world training authorization.

### Task policy and protocol belief
New experiments use `reports/phase7bc_policy/` (see `docs/PHASE7BC_POLICY_RUNBOOK.md`). Finite policy search checks full declared support, with a task criticality probe and structural baseline; exact protocol belief fixes the candidate ego action and preserves ambiguous hypotheses. History-conditioned lane ranking and typed signal evidence are optional. No Native or real-world certification claim.

### Integrated restricted policy and behavior likelihood
See `docs/PHASE7BC_INTEGRATED.md`. The new exact straight-line policy emits six-state trajectories and jerk/steering-rate controls; it is a restricted reference, not full Native SC. The learned motion-noise likelihood does not prune hard support. Resource-conditioned start is an opt-in, untrained interface. New reports use `reports/phase7bc_integrated/`.

### Partial supervision and time-unrolled response
See `docs/PHASE7BC_SUPERVISION.md` for scope, commands and exits. The factual
checkpoint remains frozen. The new declared response rollout is a restricted
conditional transition experiment; it is not the complete trained REA decoder,
not a real counterfactual label source, and not a Native certificate.

### Phase7BC Finalize
Scoped eight-objective arithmetic/evidence checks, persistent response composition stress, marked-window replay, and causal context transfer. See [scope and acceptance](docs/PHASE7BC_FINALIZE.md). No full joint training or formal SC authorization. Native CTest compatibility restored; complete server regression still required.

### Phase7BC Closure
See `docs/PHASE7BC_CLOSURE.md`. Actual resource-context adapter diagnosis, persistent factorized proposals, roster-aware resource evidence and an independently replayed restricted continuous SC chain (including a branching task). The neural context adapter is not promoted; general SC and full joint training remain unauthorized. New reports use `reports/phase7bc_closure/`.

### Phase7BC delivery
See `docs/PHASE7BC_DELIVERY.md`: source-family mechanism comparison, strict Native prerequisite handling, curved terminal-tail proof and scoped Teacher export. All new reports use `reports/phase7bc_delivery/`. The declared-domain evidence does not authorize full joint training or general SC.

### Phase7BC conditional
See `docs/PHASE7BC_CONDITIONAL.md` and `docs/PHASE7BC_CONDITIONAL_RUNBOOK.md`. This release adds a real-log history-only following probe, a declared two-world curved conditional policy with Native replay, restricted Teacher labels and a five-head declared training pilot. The declared execution adapter independently checks observation clock, Post containment and inherited completion budget. None of these authorize unrestricted real-road execution, general SC or full eight-head joint training. Keep all new reports under `reports/phase7bc_conditional/`.

### Phase7BC parallel
See `docs/PHASE7BC_PARALLEL.md` and `docs/PHASE7BC_PARALLEL_RUNBOOK.md`. Dependency-aware scoped acceptance, finite policy-family coverage, coherent world proposal diagnostics, replay-labelled task heads and eight-term scope-routed optimization. Outputs use `reports/phase7bc_parallel/`. No default-weight change, general SC or full joint-training authorization.


## Phase7BC staged integration

See `docs/PHASE7BC_STAGED_ACCEPTANCE.md` and `docs/PHASE7BC_STAGED_RUNBOOK.md`. The default parallel acceptance root is `reports/phase7bc_staged/`. Scoped diagnostics do not authorize full joint training or general SC.

Phase 7BD review-only update: see `docs/PHASE7BD_WORLD_ROLES_ACCEPTANCE.md` and `docs/PHASE7BD_WORLD_ROLES_RUNBOOK.md`. This release does not authorize full dataset production or replace default model weights.

Phase 7BE sampled physical bridge diagnostic: `docs/PHASE7BE_PHYSICAL_BRIDGE_ACCEPTANCE.md` and `docs/PHASE7BE_PHYSICAL_BRIDGE_RUNBOOK.md`. Actual review V3 checkpoints exposed missing probability mass in a declared action kernel; not a production world generator, no default weight or hard-support change. Weak finite coalition supervision and archived proof reuse only.

### Source-only distribution
This release excludes historical reports, checkpoints, and manuscript copies. Use explicit server report/checkpoint paths for replay scripts. The source manifest does not include `docs/`, generated reports or caches. The separate runbook and evidence files are not required for source verification. The protocol fixture is regenerated by its test.
