# Phase 7C Closed-loop / Training Readiness — acceptance

## Inputs and actual evidence

Current paper was reviewed without modification. Input source integrity: 779 hashes / 743 sources. Current server results: 304 Learning passed, 15 deselected; 54 targeted passed. The two stable Ackermann warmup arms reached READY (74 ticks unprimed with 30 neutral ticks, 64 ticks primed with zero neutral; priming consumed two separate ticks). Both produced one projected nonconforming sample. Speed errors -0.0034899 and -0.0037369 m/s, compared with historical -0.1713157; not matched causal comparisons. Original fixed throttle stable arm failed headroom at 44 ticks, 4.1496 m/s. No physical authorization. New short profiles are an empirical data collection interface, not an actuator bound; no CARLA instance was available here.

Stale adapter: 496/299 train/validation scenarios, three seeds, three epochs, 299 normal inputs exact per run. Mean final Expected ADE for delays 0/.2/.5/1/1.5 s: .401303/.470405/.740600/1.064874/1.657474; frozen base .401303/.475269/.751807/1.075937/1.670770; CV .556196/.640037/.816984/1.153008/1.584958. Adapter improvement limited; not default. New evaluation reuses base forward at nonzero age, pins frozen model eval mode, optionally reports retrospective physics strata and CA/oracle diagnostics. No real raw WOMD training rerun here.

## Changes

- Resource interval aggregation now binds both required ends and required roster at verifier call sites; rejects empty/missing edges or collectively missing resource. Absent obstacle collision component is None, legacy mixed-unit heuristic retained only for compatibility. No C++ changes.
- `ResourceHistory` preserves sampled exit status across cutoffs; explicit missing bits; scoped labels, not continuous clearance or online support. Actual prior 48 sequences replay: 2443 at-risk 3s windows / 52 positives, only 2 independent events.
- New finite offline SC branch-impact audit: 24 single omissions no action changes; 10 branch-group omissions, 3 expand root actions, 1 creates a discoverable policy. Not a pruning authorization or full SC theorem.
- Added proposal minimum/reserve guard, checks before each final world replay. Local uploaded Native replay, three tasks: 0.1s mean 0.107843s, 1/3 overrun; 1s mean 0.740478s, 0/3 overrun; 0 certificates at both. Different machine vs old server. No hard time limit and new 20s performance not yet tested.
- Optional unchanged declared suffix inheritance. Actual paired numeric closed-loop, 4 worlds per arm, 4/4 completions each, 20 tail cycles each; eager 170 checks/198 integrations/31.123474s manager time, reuse 0/0/1.545948s. Identical terminal states per world. Maximum tail manager time .583506s; no hard real-time or real support-change transfer claim.
- Derived byte and semantic audit of all uploaded rows: 800 scenes, 615 resource scenes, 633394 known sample contacts (19657 positive), 90425 unknown, 767 scenes with at least one track invalid now valid later; 16136 queue rows, 507 known positive, 10988 known negative, 4641 ambiguous. 5495 known speed-drop (1996 positive). Offline logistic proxy fits on existing split: queue AP .153591 vs constant .032772; speed-drop AP .388166 vs .360737. No direct comparison with previous different sample/model results, no training authorization. Only derived files were present; raw WOMD replay pending on server. Added sample regeneration, prepared polygon+AABB filter and optional disjoint whole-shard export.

## Actual local tests

- 52 associated tests passed (including 13 new cases); uploaded historical Native shared library used. No new C++ compilation.
- 317 Learning tests passed, 15 deselected, 42.30s. Overlapping suites, do not add counts.
- Actual local results in `docs/evidence/phase7c_closed_loop/` including raw derived audit, rolling history, branch impact, budget, inherited numeric execution, and test logs.
- Current full planner/REA training, actual complete sensor support, physical error bound and real simulator closed-loop remain unaccepted. New profile interface and raw regeneration require user's actual CARLA and WOMD data. No weights or paper changed. No full eight-signal training authorization.
