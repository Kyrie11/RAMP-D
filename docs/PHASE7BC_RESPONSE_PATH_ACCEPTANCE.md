# Phase 7BC response-path — implementation and acceptance

## Scope and decisions

Review of uploaded server result: CTest 3/3; native four full batches 467,349,210,231 passes (sum 1257 executions, may overlap); learning 183 pass / 5 deselected. No raw v2 rows or generation summary in new result archive. V2 rolling same cohort: cutoff AP .40243, leader oracle .57979, world oracle .61114. Stopped >=2s AP .33443/.55614/.61324, >=3s .38617/.63976/.70134 (respectively). Oracle not deployable; repeated anchors clustered; raw logged states not perception. Original vs rolling incomparable as pure ablation. No old ordinary checkpoint same-cohort comparison. Keep v2 and ordinary model as baseline.

## Implementation

- response_path.py: 10Hz fixed-horizon v3, per-tick reversible frozen-anchor projected gap and relatedness, leader velocity/mask, signal GO/STOP/unknown, exact sampled target replay. No physical permission, receipt, or continuous occupancy claim. Optional exact rational Lipschitz narrowing requires externally justified speed bound; never impute WOMD by default.
- reversible_response.py: empirical logit + residual (known declared mechanism); causal GRU with separate static base; probability mixture after survival product. No legality gate in actual-driver candidate.
- export_response_contract_sample.py: bounded raw replay (20/20 default, <=150/150), stratified examples + PNG, per-sample occupancy count bounds, rejected geometry anchors logged. Retain raw geometry evidence and UNKNOWN.
- audit_response_path.py: same-cohort history ablation, leader-only reversible oracle, train-only history-matched abstract candidate path library. Signal paths exported but not yet learned here. Scene clustered AP bootstrap, explicit proposal coverage; no validated full world or online permission. No ordinary frozen checkpoint adapter yet. Rare-event initialization train-only. Missing data mask distinct from zero.
- probe_response_residual.py and probe_final_schedule.py: actual declared tests on exact previous 432 runs, prior diagnostic checkpoint plus hash-bound task labels; no default checkpoint update. Optional independent Native task replay on server. 
- world_distribution/response_hazard: reject represented mass > 1 even when residual unquantified. planning_coverage: reject invalid positive cell even if aggregate FAIL. occupancy_review: simultaneous sampled capacity lower/upper bound, unknown all-actor upper without full roster. Native microcase --time-aligned optional independent replay; static wall negative check, not default replacement.

## Executed tests and results

1. Regenerated declared source files; all three SHA-256 exactly match eight_routed/summary.json. Full declared label replay in schedule smoke. 432 runs; 32256/16128 marked windows. Residual 6 training runs, 32368/15444 conditional rows. 3-seed mean BCE MLP .076039, empirical .074535, residual .071623; Brier .026308/.025996/.024741. Empirical residual improves BCE in all seeds; FP increases relative to empirical, no real-driver claim. Declared gate only.
2. Eight-term diagnostic continuation: 3 seeds x 3 schedules, 8 active updates per term (protected excludes Event, Observation, Viability, Deadline; not equal optimizer step counts). 32 random training batches, task batches sampled by 3 families. Gradient conflict rates J/O 24/32, J/C 13/32, O/C 30/32, V/M 20/32, V/D 21/32, M/D 23/32. Shared checkpoint only; not population proof. Protected split freezes old marked and V/D exactly, lowers max margin overestimate but collision MAE increases; no promotion. Native task labels hash-bound from prior uploaded evidence, not locally regenerated due missing MPFR headers. See JSON.
3. Full local Python learning regression: 192 passed, 5 deselected Native dependency cases, 21.67s. New 9 plus previous 9 targeted tests: 18 passed after final plot/native CLI changes. Synthetic 8 train/8 validation row fixture executes v3 training and proposal end-to-end; no meaningful data performance claim. No real raw WOMD v3 generated in local runtime; server data inaccessible. No actual new CARLA/SUMO run. No full-scale generation.

## Next gates

A: new native regression and time-aligned optional path. B: declared smoke reproduce with Native task replay. C: sample20 source replay + visual/numeric QA. D: bounded v3 training with same-cohort comparisons; extend to 150/150 only if C passed. No 2000/1000 or full production. Need independent site/log family split registry, full ordinary checkpoint adapter, actual ego perception/protocol delivery logs and real shared-resource generated decoder, action-conditioned response and separate task candidates. For causal supervision keep real factual executed actions; use structurally exogenous route constraints, geometry and reachability for unobserved alternatives, and small A/AA/B simulator interventions (not human CF truth). 

## Known boundaries

Geometry only first nearby crosswalk, not final resource inventory. V3 nearest neighbor abstract condition library not an integrated joint prediction. Missing true driver state remains latent. Native aligned screen uses declared fixed guard per slab and conservative all-actor guard checks; no proof of roster completeness, noncompliant behavior model, dynamics calibration, terminal SC. Finite SC-critical signature equality not arbitrary continuous policy completeness. Task head values rank only. No claim of publication-ready integrated planner, no new theory guarantee. All labels remain review-only.
