# Phase7C supervision quality — scoped acceptance, not production release

Base: supplied 979-entry four-layer release. All original labels, checkpoints,
WOMD cache, Planner, Native and paper remain unchanged. This release adds
read-only audits, an optional frozen uniform prior training control, and more
interpretable factual plots. It does not create new human latent labels.

## Actual server evidence and new replay

- Reference index 90,927 rows / 3,000 scenes; source-reference replay PASS,
  not all labels authorized for training. Raw geometry regeneration 30 scenes,
  30 geometry/signal, 265 speed-drop, 450 queue records; zero mismatches, 20
  serialization-only differences. Direct contact differential 18,197 samples,
  zero mismatches; same geometry contract, not independent physical oracle.
- Factual Seed17 checkpoint replay exact; 561 scenes, 491,836 knots, 18,771
  actors; ADE .365716, joint minADE .335844, CV .518432. Common test 179/300;
  old .357760, new7 .385280, new17 .363538, new27 .409782 (closest). No scale
  benefit established. Do not tune on common holdout or switch production Base.
- Indexed partial starts: 21,122 validation, 585 known positive, 14,665 known
  negative, 5,872 ambiguous. Conditional AP .215127, partial NLL .200432.
  Paired Brier identification interval at 30 steps [-.006247,.006587], crosses
  zero. Separate complete-window factual proxy: 342/8,834 start, 1,233/3,991
  deceleration; not the same targets. End speed is last-window chord speed,
  not instantaneous deceleration. No inferred driver intent, awareness or
  causal reaction. Original thresholds retained; report actual ingredients.
- Exact protocol source and label hashes match server checkpoint. 2,694 risk
  episodes; validation 894: 750 begin outside/no entry, 144 at entry gate,
  none while occupied, 360 with own perceived release. Every episode moves
  within 1–4 risk ticks. No natural censor. Do not call this a human rule
  reaction label. Stress test nonmoving policy tests termination only.
- 72 held-out pairs x 8 coupled random draws per hypothesis (seed701). Old
  threshold rollout zero error is not probability accuracy. 119 ticks:
  neural sampled pair delta MAE .094752 m, empirical .030491 m, exact 0;
  exact paired non-ego motion fraction .598958/.904514/1; full command path
  accuracy .819444/.960938/1. First joint mark hit fraction 1 for all: it is
  insensitive to late divergence. Conditional scores use hypothetical private
  profile, do not imply real public forecast performance. Draws not independent
  scene evidence; shared per-tick/actor uniforms a declared coupling, not an
  identified human causal coupling. Exact and empirical baselines retained.
- Current 4/15/30/59.5s horizons correctly reuse one path and cover delayed
  controller response. No-change first mark does not imply no later change.
  At 30/59.5s true paired command mismatch fractions .066667/.154762 in heldout
  time knots. No physical timing guarantee. Last stored frame's next action
  not used for path-target horizon; episodes may use its recorded action.
- Perfect declared proxy history (all sampled positions + ego own release)
  partitions 24 hypotheses into 12 classes by tick8 for all heldout family/arm
  combinations, average 2 remain even tick119. This is exact observation-model
  diagnostic, NOT operational posterior, no use of future or hidden world ID.
- Retrain hazard seed7 with prior_epochs=0: same threshold rollouts, validation
  risk NLL .0279178; no gradient steps on prior, uniform remains. This avoids
  fitting balanced enumerated hypothesis frequencies without information.
- CARLA raw replay: 24/24 semantic and 24/24 XYZI frames, 36,665 raw points,
  exact hash and cluster membership/boxes; centroid tolerance 1e-5 m for
  floating reductions. A/AA 32 semantic target hits each, B zero +520 blocker
  hits. One static family, semantic byte repeats, zero detection/occlusion/
  free-space training labels. No awareness truth. Raw sensor clusters are not
  actor boxes. ROADWork bounded pixel audit PASS, mapping not verified,
  one zero-size val annotation excluded from geometry. No metric/event labels.
- Task scores from original server certificate binding: 44 known validation
  candidates, 6 positives, 38 scoped negatives, 10 unknown; AP1, 3/6 TP at .5,
  top1 certified in 6/6 positive groups. Margin road/collision 3/6 each above
  certified lower-bound targets. Fixed decision 3 known, observation separation
  54, public clock MAE0. General deferral still null. This is score audit not
  independent Native proof replay. Never promote fixed-candidate negatives to
  general prefix infeasibility. No new general deadline values fabricated.

## Admission by loss and remaining work

|Loss|Retain now|Missing / acceptance needed|
|---|---|---|
|Joint|factual logged-prefix density; declared risk and paired paths scoped|actual paired simulator responses with varying conditions, yielding/slowing, prolonged/censored wait; unseen response mechanisms; public-only hypothesis inference; no intent labels|
|Event|known protocol clocks/versions, sampled signal auxiliary|same external event identity + effectivity/expiry; multiple actuated changes and paired effect, not first event alone; deterministic known events computed|
|Occupancy|sampled geometry/contact, exact declared swept slab separate|real source reentry and invalid intervals, capacity/conflict; independent continuous proof only Teacher|
|Observation|receipt, semantic raw hit and measurement-only clusters separately|multi-site pose/range/occluder, independent detection annotations, interval silence; human awareness latent, not zero-hit negative|
|Causal|matched simulator pairs with exact common conditions|external-event invariance and actuated mediator chain; pair effect positive and zero cases; no arbitrary real counterfactual|
|Viability|fixed candidates / complete finite prefix class, UNKNOWN masked|new finite task families with complete search, certified positives and scoped exhaustive negatives; same prefix and support|
|Margin|separate certified lower-bound components|same-prefix comparable constraint slack and ranking, new tight cases; one-sided overestimates measured, no learned authorization|
|Deadline|fixed option clocks and declared separation|same-prefix D_defer interval plus upper/lower separation witnesses; no separator/infinite distinct from missing, no general training until evidence|

Training sequence recovered from historical Markdown (lines 82549–82608,
90515–90552): factual -> persistent response -> protocol/observation -> task
heads and search value -> selective system tuning. AdamW, pretrained LR
1e-5–1e-4, new planning head 1e-4–1e-3, clip5 as experimental starts; old
specialist LR .003/batch128/25 epochs applies to finite task pilot, not every
head. The declared hazard run .01/batch256/20 epochs is a reproduction, not
optimal production config. Only active authorized targets, per-head denominator,
no optimizer update of inactive parameters, grouped splits, monitor shared
parameter gradient conflict and actual downstream effects. Do not select on
common holdout. No blanket 8-loss training permission.

## What this release does not do
No new raw WOMD access, no new SUMO/Waymax/CARLA session, no Native proof replay,
no new metric roadwork labels, no full 2D REA gradient-through-controller, no
new mathematical teacher. Projected/Waymax/SUMO supplements were not included
in latest upload and remain review-only. No automatic learned-weight promotion.
