# Four-layer supervision completion: evidence and limits

The paper's eight losses share four evidence layers: factual logs; derived or
weak targets; small matched interventions; independent mathematical Teacher.
See PHASE7C_SUPERVISION_COMPLETION_CONTRACT.md (unchanged). This release adds
new supervision views of the exact declared paired grid, and an external-rule
pair adapter, not a wholesale new dataset or a new safety model.

## New label schemas

- response_episode.v1: named declared role, persistent hypothetical profile,
  eligibility onset, at-risk nine-dimensional sequence (no exact permit input),
  first move or termination, observed-risk count, source digest, family/split,
  0.5 s clock, scope. Hit terminates hazard supervision. No hit by observed end
  means survival over the observed window, not permanent no-response. Eligibility
  interruption is a competing end of the risk episode, not independent censoring.
- response_pair.v1: same initial state, observation and configuration, wait 0/8,
  full 119 target knots on both arms, same three non-ego response actors and shared
  controller. Samples and swept entry/exit are separately labeled. Command,
  permit and each actor's perceived release remain distinct. Actuated controller
  events do NOT use external invariance loss. One pair serves Joint, Occupancy,
  Event, Observation and Causal. No mathematical Teacher target is inferred.
- projected_paired_supervision.v1: exact projected rule replay (not real-world
  counterfactual), shared schedule for ego-only pair, separate rule-only pair,
  receipt vs local detection, valid masks for early stop. Source scenario/digest
  and split bound to original manifest. Review only; no optimizer reads these rows.

## Training

ConditionalREAResponse reuses ResponseHazard. Stage 1 fits conditional first-move
hazards from known at-risk labels. Stage 2 generates paths on the existing exact
controller/geometry, and fits a public prior over 24 declared hypotheses using
trajectory energy score, occupancy/state Brier, joint first mark and matched
marginal motion difference. Same hypothesis on all ticks and shared prior
between arms. Neural threshold is a representative deterministic rollout,
not full stochastic response prediction. No end-to-end causal gradient through
discrete action, no new online FactualJointModel/REA weights. Known rule, geometry,
profile and continuation are part of the declared world and not empirical human
truth. Exact mechanism or simple empirical baseline remains preferable here.

Local replay: 432 runs, 216 pairs, 2694 episodes, all eventual moves; original
source hashes match server audit. 144/72 pairs and 1800/894 episodes train/dev.
20 hazard epochs + 40 public-prior epochs. Neural risk-step NLL 0.0279178, pooled
age 0.604577, profile-age 0.00514746. Conditional free rollouts neural and empirical
both exact on this finite grid. No gain over exact/empirical model; fitted prior
not better than uniform on balanced grid. New data must include genuinely
unresolved/never responding, moving deceleration/yield, noncompliance and
unseen profile/geometry/controller combinations, not more copies of old rows.
Administrative truncated views (558/366 censored at 1/2 ticks) are only diagnostic.
No general physical or safety result.

## Eight losses: remaining acceptance

|Loss|Currently available|Next source and missing signal|
|---|---|---|
|Event|logged signal auxiliary, declared lifecycle, marked coupling|external versus actuated, version/scope, effectivity/expiry, event existence separate from censor; controller logs and projected review|
|Joint|WOMD factual, declared paired progress, conditional hazard|common heldout, simulator response on same public prefix, new genuine censor and yielding/slowing; no log-as-do|
|Occupancy|source-bound sampled footprints, exact declared path|exit/reentry, geometry uncertainty and capacity/conflict; continuous only by Teacher|
|Observation|declared perception and receipt timing, existing weak stale histories|CARLA raw visibility/detection with identity and clocks, sensor uncertainty; not actual human awareness|
|Causal|declared matched controller response and projected invariance review|new SUMO/Waymax/CARLA scoped pairs, actual event schedule binding, mediator flow; not real human causal labels|
|Viability|162 fixed candidates, 54 finite prefix groups|new same-prefix complete finite class with hard negatives and UNKNOWN|
|Margin|road/collision lower bounds, separate masks|tight resource slack, friction, terminal inclusion with units; never use learned margin as proof|
|Deadline|fixed-option and declared observation timing|same-prefix D_defer lower / separation upper with alternative routes and no-separator cases|

Current server common holdout: 179 of 300 admitted, old model top1 ADE .357760
vs new .385280/.363538/.409782 on shared closest. Scene-paired resampling interval
for new17-old includes zero; training scale improvement not established. Index
90,927 rows review-only; start proxy has rare positives and partial sets. First
eight-head run had 8 updates, not convergence; event/obs losses worsened. Teacher
validation 6 positive, 38 negative fixed-candidate, 10 UNKNOWN, 3 true positives;
6 of 12 margin-component predictions overestimated certified bounds. General
deferral null. Actual server task labels/prefix weights/lifecycle bound hashes
checked, Native proof replay not redone. Local archived certificate differs
from server report; use original server certificate. ROADWork reports 48
mechanism rows/38 unique images (7416 source images), not metric rule labels.
All raw dataset and simulator audits in runbook require server execution.
