# RAMP-D decision and evidence ledger (engineering only)
Do not copy this ledger into the paper. Negative experiments must remain available. Each row is scoped to the corresponding evidence, not a general proof. Reopen an architecture decision only when new independent task evidence contradicts it.

| Decision / prior evidence | Retain | Reopen only if |
|---|---|---|
| Real-data persistent modes, partial response and pathwise world mixing | factual baseline + persistent modes; sum pathwise probabilities; missing labels remain set-valued | independent resource/closed-loop test demonstrates a better model |
| WOMD release CDF improvement concentrated in two windows; SUMO no gain; CARLA expanded feedback does not improve clearance counts | feedback optional, do not restart GRU/basis search | paired task-level benefit including inference cost |
| Single-event metrics do not imply continuous opportunity; initial/final/re-entry and clear suffix are separate | full common-path occupancy and joint IDs; continuous tube checks separate | concrete replay mismatch or stronger scoped proof |
| 96/160/2560 finite resource tasks and 198 boundary stress tasks | scoped distribution pretraining, targeted boundary diversity, independent calibration, detach completion gradient | independent continuous task supervision supports transfer |
| Shared evidence does not imply shared gradients | typed masks, staged training, no optimizer step on empty targets; no default gradient projection | controlled full-model ablation |
| Exact prefix grouping, dynamics cache, footprint reuse | keep; no statistical pruning of certification support | cache identity or independent replay fails |
| One difficult four-world task adaptive faster than cheap; six new declared variants adaptive and cheap both 4/6, fixed 3/6, adaptive more integration | adaptive option, cheap/fixed comparators; no learned selector promotion | independent maps/traffic/mission and budget-adjusted gain |
| Numerical 4-world nonzero jerk and 36 integrated cycles work | preserve declared numerical baseline | independently replayed counterexample |
| SLSQP nominal success not equivalent to tube terminal containment; new 3 tasks 0/3 certified | robust tightening/recovery, do not relax verifier to fit optimization | new optimizer provides meaningful certified improvement |
| Physical CARLA first projected sample failed, 1071 new response samples not bounds | separate controller and model, collect command readback and wheel angles; Ackermann candidate not authorized | independent disturbance contract and repeated execution conformance |
| Delayed target missing current anchor; persistent registry solves identity retention, not belief completeness | public measurement/arrival clock, independent roster, no hidden truth | actual tracked support/reappearance tests |
| Conditional reachable support: 108 queries 4752 sampled checks, zero misses under declared bounds; unknown roster never clear | separate observation and conditional outer geometry | independently established physical bounds and roster coverage |
