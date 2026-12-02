# Phase7BC clock contract — acceptance / 验收

## 目标
修复真实 WOMD 采样时钟检查，阻止时钟及离线未来条件污染学习输入；增加可复核的 sampled supervision 合同；诊断声明机制残差假阳性；有限策略覆盖保留成功机会。不更新默认权重，不更换 Native 默认验证器。

## 实验来源与结果
- 用户上传 `phase7bc_response_path.zip`: CTest 3/3, Learning 192 pass/5 deselected, Native full batches 496/327/233/210, task_native_replayed=true; aligned geometry positive conditional; closed guard, static obstacle and missing posterior atom UNKNOWN. No V3 sample or V3 GRU report. Counts may overlap.
- 用户此前上传 `phase7bc_staged.zip` 的 `derived_all_manifest/raw_queue_context.jsonl`: 16,292 rows, 756 unique (scene, cutoff) windows. dt min 0.09880 s, max 0.20002 s. Original 1us filter accepts 0/756 future windows; new 5ms step/50ms max phase filter accepts 752/756 (train 468/471, val 284/285), rejects 4. Not raw V3 rolling replay. Thresholds are explicit pilot policy, not WOMD certification. No timestamp resampling.
- Regenerated declared grid source SHA256 `6e2275bef6179cf891afa30542c154e7d5eabf5905a53373d43dbe4e18ea1b2c`, matches uploaded. Empirical AP .646662, MLP mean .718220, residual .740231; BCE .074535/.076039/.071623. Residual extra FP by seed 33/0/51, all REACTION_WAIT (age 1 or 2, delay 2 or 3, actor a, has leader, not entry). No blocked FP under declared gate. Truth delay used only for error grouping. Not real behavior or planning performance.
- Local Python regression 197 passed, 5 Native dependent deselected. 5 new tests independently rerun after adding verifier assertion. Targeted 28 passed/1 deselected. No fresh Native build here (MPFR header unavailable).
- Artificial source smoke: 4 train + 4 validation scenes, 16 response rows, 8 geometry anchors, 14 sample strata, 21 fit/proposal report rows (3 seeds × 7 outputs), one epoch; synthetic cohort has no known negatives in validation, not a performance result. Exported-evidence consistency PASS. Mocked manifest/reader in tests, not genuine WOMD protobuf replay.

## 修复和失败案例
1. Exact 10Hz check failed on real timestamp jitter; explicit policy NOMINAL_10HZ_STEP_5MS_PHASE_50MS_V1, per-window reject with reason, history gap truncation, original timestamps retained. Malformed nonmonotonic clock remains fatal. Old partial directories must not be reused. Rejected windows are a selection effect; compare counts and bias before any scaling.
2. Condition count was mistaken for elapsed duration. New sampled span starts at zero, resets on unknown/false; nominal dt is used only in the diagnostic network. Stationary history is actual sampled elapsed time, not continuous proof. Actual driver awareness absent from WOMD; recorded GO span is oracle proxy.
3. Anchor-condition input explicitly separated from offline path, independently replayed; training-library matches only anchor features and masks, excludes own scene, never selects paths using validation future. Borrowed path still abstract, not physically valid or calibrated world probability. Signals enter separate oracle ablations, not proposal. No history adapter to original frozen start model yet.
4. Export actual sampled displacement distances, threshold and support, no imputation. No verified speed cap in WOMD; Lipschitz tightening remains opt-in with independent evidence. Missing values not negative. Consistency audit checks output hashes, row/source/clock links, labels, path anchor, sampled occupancy and evidence files; not independent raw truth or visual audit. Raw geometry exported even when no crosswalk (recorded signals retained). Crosswalk-only proxy, no complete road/resource mapping.
5. Optional opportunity_signature retains PASS-cell extrema at each public history even for mixed verdicts. minimum_cover(..., preserve_opportunities=True) is an exact finite-table check, not deployable critical-world oracle or hard-support reduction.

## 冻结边界
- Preserve response distribution math and joint Event/Observation mass math; learned response, full world rollout, actual ego perception and real eight-term labels remain open. Do not normalize away unknown mass. Do not promote models using synthetic or oracle results.
- SC-critical is online ordering plus offline diagnostic teacher; full support remains independent. Fair finite search with adequate budget is different from arbitrary continuous completeness.
- Viability existing ranking baseline retained; independent tasks needed. Margin separate head asymmetric loss candidate only; Deadline deterministic known clocks vs true decision deferral distinguished. Occupancy Native aligned path conditional only; external roster, dynamics, terminal tail and real actor violation support not proven. No final training configuration approved.
- All generated labels review-only. No 2000/1000 expansion or full WOMD export until real sample inspection. No new SUMO/CARLA runs. No default weights changed.

## Evidence
JSON summaries and local regression log under `docs/evidence/phase7bc_clock_contract`. Server must run the new release and return sample audit + real raw labels and PNG, only then bounded training.
