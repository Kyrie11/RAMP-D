# Phase7C Training Quality — acceptance and remaining gates

Source: uploaded First Training (922 hash entries), paper `AnonymousSubmission2027(10).tex`, server `phase7c_first_training.zip`. Paper and previous weights unchanged. Prior evidence is identified separately from new experiments. No CARLA instance, no fresh C++ build, no raw WOMD full-scale regeneration; uploaded Native library reused.

## Server evidence
- 383 learning tests passed, 15 deselected. Three factual runs on 1141/561 accepted train/validation scenes: top1 ADE 0.396470, 0.365716, 0.405326 m versus CV 0.518432 m. Original 99 validation IDs and new 561 IDs disjoint; no same-scene old/new claim. Seed7 scene-mean paired CV gain 0.180361 m (scene bootstrap 95% 0.149327–0.213346; not geographic independence).
- Six hard runs, same task digest and root paths, 23 checks / 61 integrations, each 4/4 declared worlds and zero suffix checks/integrations. No learned incremental benefit. The old Base in server hard runs is not the expanded factual model.
- Scoped eight-loss training replicated; no shared encoder proof, no default replacement. Fixed curved policy task validation: 3/6 positives recovered; 38/38 negatives, 10 unknown excluded; 6 of 12 margin predictions high. Deadline fixed scope only.
- Delta requested 8000 train records: 4563 geometry-admitted, 3437 rejected. 30 sampled records; 960 output rows replayed, 26381 direct contacts matched. Not full new data release; raw delta/mapfree and index absent. Existing 90927 reference index reused.

## New actual local evidence
- Factual-only independent audited loader + optional model interfaces: seed17 new base integrated into hard task; 4/4 declared worlds, 23/61, 20 inherited suffix cycles; ~13.39 s local only.
- Candidate slab memo: three alternating same-certificate pairs, all full output evidence identical; average 2.178245 -> 1.487976 s (31.7% candidate check reduction). Same 6 native replays per arm. Cache bounded per search, keys bind certificate/clock/control/geometry/road, no world-specific verdict memo; final independent verification unchanged. No hard realtime claim.
- Fixed candidate 162 rows aggregated into 54 finite prefix groups: train 8 positive/20 negative/8 unknown, val 6/10/2. Not general continuous existence labels; no new training authority.
- Joint paired first-mark correction on exact source hashes and frozen original heads: paired NLL 1.818590 -> 1.077201, event NLL stable, observation NLL 0.932715 -> 0.907897, observation change Brier 0.070312 -> 0.073480 (worse). No true full clock alignment or task value proven. Statistical mass binding preserves unmapped residual and independent roster; offline only.
- 216 matched declared protocol pairs, 864 multihorizon rows (8/30/60/119 steps); motion changes all 216 throughout; command/obs changes 0/0/188/192. No external invariance labels fabricated, not real causal truth.
- Temporal history scores differentiate five candidates (0.667/0.633/0.6/0.6/0.6), order and outcome unchanged. No history network warranted.
- ROADWork 48 visual task mechanism rows / 38 unique images, six distinct video groups per split per mechanism. Existing 7416 reference identities checked, invalid boxes isolated. No new actual imagery inspected, not official GPS benchmark or actual event/awareness/causal labels.
- 62 targeted tests passed, including five new tests. Full new learning suite and server wrapper not rerun. No paper edit, no safety disturbance expansion, no new physical authorization.

## Next gates (not delivered as completed)
P1: rule/observation identity-aligned joint hypotheses, public belief and condition-response into CCG and task proposals; matched same-support task ablation. CCG general multi-route conversion and actual dynamic learned rollout remain incomplete. P2: audit old and incremental source/feature/mask compatibility, link data to label-specific admissions; expand scarce resource events and independent hard families, no raw replay as causal truth. P3: same-state compute-action teacher for verify/fine/expand/forecast (not infer optimal unexecuted action from historical logs); retain Cheap baseline, optional learned ranking; benchmark actual deadline behavior and asynchronous versioned commit. P0: physical L3 remains pending. All optional model weights remain candidates until independent task benefit; no online gradient adaptation.
