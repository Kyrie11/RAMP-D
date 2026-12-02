# Phase 7BC response contract — 验收报告

## 1. 目标与边界
基于用户提供的 AnonymousSubmission2027.tex、Phase7BC staged 源码、前序实现记录以及 staged/recheck 输出。保持论文八项损失、非预见性公共策略、完整协议支持独立验证；不替换任何默认 checkpoint。不修改 C++ 数值内核。当前发布是 1.0.0.dev0 的独立增量源码发布，以新 MANIFEST.sha256 区分。禁止从统计分数直接授权控制。本轮目标是修正标签和联合质量合同、做真实派生标签的条件价值诊断，并准备分阶段扩大数据，而非声称完成 REA。

## 2. 上轮实际结果
服务器 DAG 21/21 scoped pass；上传 native full JUnit 四组 467/349/210/222 = 1248，无 failure/error/skip。两份结果的 queue/world/staged8/staged32/derived_stream 汇总一致，lazy/moving 并非逐字节一致（证书哈希不同）。432 个声明队列 runs，15444 个 holdout rows、894 positives；144 对 leader/follower 延迟传播成功属于声明机制。三种子 BCE history .149895, gap+perceived .117516, age neural .076039, empirical age .074535。保留经验模型，真实驾驶响应未冻结。Wait-context seed7: ADE .43451→.41641、hold .01372→.00578、start .70144→.75533、TP25→10/60、AP .56699→.56851。保留普通启动 checkpoint。

联合标记 16128 windows：独立乘积不相容质量 53.4456%，分别投影 2.0783%，真实边缘独立乘积 1.9345%，共同路径 coupling 0（构造保证，不是 accuracy）。独立头未表达质量 event .40975 / observation .41183 不等于共同世界剩余质量。旧 bridge 的 softmax 为条件排序，不能冒充完整质量分布。新接口要求明确 residual，未知时返回 UNKNOWN；零权重世界不删除。

Lazy score-first 2/8 cells，reverse 7、unranked 4；late 3/4；budget 1 UNKNOWN。六次执行属于声明曲线模型。D=[1,1] 只对固定前缀/尾部有限族；一般 D 未知。Moving 是两组轴对齐平移障碍盒，非真实车辆控制器；256 world slabs，road lower .970586m、collision axis lower .086764m、768 独立采样检查；不声称真实连续轨迹或 CARLA。

## 3. 实现
- `datasets/response_evidence.py`：v2 review-only 原始记录派生，连续低速历史时长下界及左删失、朝向投影间距、前车空间变化(相对本车 cutoff)、STOP→GO 候选、同源同 split 滚动 anchor。历史和未来分区，未来时钟仅为标签元数据。信号记录不是个体认知，不直接作为公开输入。
- `learning/response_hazard.py`：log-space 首次达到阈值分布、部分标签允许集合 NLL、全未知掩码、世界混合区间。无合法许可硬门槛；`provenance` 是接口检查而不是自动来源证明。
- `datasets/world_distribution.py`：`partial_coupled_mark_mass` 对共同路径累加联合、边缘与 UNKNOWN residual，非归一化子概率；尚未连接完整在线 REA decoder。
- `native_multi_actor_screen.py`：可选 `time_aligned=True` 共同时钟细分，重用已认证源 segment 外包络；明确静态物理障碍 polygon。新路径只做 scoped geometry/guard screening，非完整 roster/动态/终端/安全证明，旧路径不变。
- `planning_coverage.py`：拒绝与 PASS 自相矛盾的已命名负 road 或非正 collision margin。候选搜索不缩减 full support。
- `scripts/build_response_manifest.py` / `export_response_evidence.py` / `audit_response_evidence.py`：受限 manifest 扩展，原始 digest replay，输出摘要最后写入、哈希和 source identity 验证、固定 30-sample 时域、分种子和条件子组诊断；最大场景/行数控制。保留 base manifest 的过去 validation exclusions（不保证所有历史实验和地理 log-family 隔离，扩大前另审查）。
- `scripts/audit_task_head_scores.py`：原权重的候选组排名与 margin/deadline 基线，标签/证书哈希核对；权重哈希记录而非独立签名。`train_curve_task_heads.py` 将 Native import 延至真正生成证书标签时，避免纯模型诊断错误依赖 Native。
- `export_derived_supervision.py` 新增 binary known crossing/no crossing/ambiguous 计数，保留旧 start_known（仅有采样证据）字段兼容；旧 known 不能作为 binary mask。

## 4. 本轮实际实验（本地，上传的 v1 文件）
800 manifest scenes；其中 471 train/285 val scenes 有队列 rows。16292 rows，train 363 positive/6738 negative/2950 ambiguous；val 161/4214/1866。全歧义 4816，128 完全无信息。模型 3 seeds ×5 variants ×8 epochs，旧验证集已被检查。所有 15 次在 .5 threshold TP=0 FP=0。下表 AP 与 Brier 仅在确定标签上，NLL 在非平凡允许集合上。忽略删失机制假设可能不成立，不是无偏总体估计。未来 oracle 只能离线研究关联。实际驾驶员反应时刻、真实因果效应及完整队列均未识别。

| variant | AP | Brier | NLL | leader subgroup AP | signal subgroup AP |
|---|---:|---:|---:|---:|---:|
| constant train known rate | .036800 | .035651 | NA | .030328 | .096552 |
| cutoff only | .023428 | .056335 | .321017 | .021589 | .197793 |
| logged cutoff signal oracle | .023257 | .050777 | .308102 | .020774 | .197890 |
| realized leader oracle | .026803 | .048882 | .285831 | .370573 | .210090 |
| realized signal oracle | .023314 | .052815 | .314117 | .020789 | .217411 |
| realized world oracle | .026851 | .047272 | .278094 | .358391 | .252259 |

Leader group 1220 known /37 positive, signal group 145/14. 全体 AP 未超过常数，不能替换普通启动权重；前车未来信息在特定子组有价值，但不是在线结果。v1 无可比长期静止时长，v2 rolling 待服务器实测。新 v2 未在原始 WOMD 运行，不能宣称有效性。原普通启动 AP 不同 target/cohort，不可直接比较。

Task frozen audit: 54 validation, 44 known, 6 positive, 10 unknown. AP 1.0 on known, TP3 FP0 at .5. 18 groups, 6 certified-positive groups, all first positive rank=1. Road MAE .026378m (3/6 overestimates, max .038003m), collision MAE .109428m (3/6, max .170166m). Fixed decision MAE .007071 on 3 rows, constant1 exact. Observation separation MAE .093767 on 54, explicit receipt clock exact in declared family. Retain viability as scoped ranking baseline; margin only auxiliary ordering; deterministic deadline/clock preferred when exact. No formal D generalization.

32-update simultaneous/branch relative validation loss (%) joint -0.10, causal -3.49, event +7.50, obs +6.42, occupancy -5.97, viability +1.75, margin +28.68, deadline -4.99. Staged joint -.21 causal -1.95 event/obs 0 occ +2.68 viability +.13 margin +9.41 deadline -2.74. No schedule uniformly improves. Simultaneous/branch equivalence on disjoint parameter routes, not proof of optimality; staged differs in encoder freezing/optimizer reset. Initial guards had already been seen. No default promotion. Keep diagnostic lr 1e-4, clip 5, separate masks; fresh scene/family validation and planning metrics before scaling. Task shared cosine margin/viability -.5927, deadline/margin -.2770 (single batch). Use independent head routes and compare gradients on independent groups before experimenting with multiobjective balancing.

## 5. 八项生成合同 / 冻结范围
| loss | 可用标签与数据 | 必须保留的未知和禁止事项 |
|---|---|---|
| event | protocol issue/effectivity/source/scope/interval；仿真或真实控制器 | WOMD recorded light change 仅代理，非隐藏事件/发布时间真值 |
| joint | WOMD/AV2 factual actual ego prefix; sampled first-crossing supplementary | alternative ego action only paired interventions; missing validity censored; actual future other actor states not online inputs |
| occupancy | sampled footprint/polygon contact with valid size/pose；Native swept verified for continuous labels | sampled free ≠ continuous free；map association、births/roster uncertainty；capacity 同时而非整段并集 |
| observation | actual visibility/detection/receipt separate；clock/source binding | unknown receipt ≠ no receipt；silence only under declared timing model；no hidden true awareness online |
| viability | certified positive candidate public policy; proved complete finite-class negative | single failed candidate ≠ initial belief nonviable; UNKNOWN masked |
| margin | independent continuous road/collision lower bounds with units, scope and certificate binding | NN regressor not certified lower bound; retain component-specific overestimate |
| deadline | same prefix/class, fixed decision vs latest start vs general D vs Tobs separate, interval censor | unknown general D stays null, no mean latency as guarantee |
| causal | paired simulator interventions shared initial/exogenous seed, actuated pathway through flow/controller | no causal effects from factual association, enforce external-event invariance only where declared |

Frozen math/label semantics, not global source authorization: existing source contracts for declared evidence remain, v2 review-only. Need sample visual checks, raw source audit, split audit, true protocol logs and certified case expansion before eight-head training. For full online integration: public information → propose exogenous and actuated worlds → resource updates → other-agent response using hypothesized prior awareness → footprints/occupancy → awareness/observation endpoint → common path weights, posterior and residual → candidate ranking → independent complete support verifier → public fallback/CEGAR. Do not substitute log future truth or soft probabilities for hard support.

SC-critical: freeze search ordering interface; no general planning-sufficient claim. Finite signature equivalence preserves verdicts, minima, times, public-prefix partition for fixed complete roster/class; does not establish continuous completeness. Do not claim reduced support certification. Only pursue stronger theorem if abstractions have simulation relation/robust inner predecessor/observation refinement and independent full verification; ICAPS main experiment can use scoped search + full verifier.

## 6. Tests, failures and acceptance
Local pure learning regression 183 passed, 5 explicitly deselected native-dependent cases (including pre-existing moving). New tests 9; targeted 18 passed/1 deselected (overlap, not additive). New audit initial import failed because pure task scores pulled Native backend; delayed native import fixed, reran actual frozen score audit. Raw label ambiguity and future clock jitter corrected; NLL and tie-aware AP verified. Build fresh CMake FAILED due to missing MPFR/GMP development files, no fallback. No new Native certificate replay, no raw server WOMD access, no CARLA/SUMO run. Uploaded Native results are historical evidence only. Do not promote default weights. Full REA / general SC / real simulator / full WOMD / all eight training = NOT ACCEPTED. Next server run bounded v2 and Native regression, inspect subgroup AP vs comparable baseline, scene bootstrap uncertainty, time-aligned geometry witness and sample plots, then expand. The precise commands are in PHASE7BC_RESPONSE_CONTRACT_RUNBOOK.md. JSON summaries and logs in docs/evidence/phase7bc_response_contract/.
