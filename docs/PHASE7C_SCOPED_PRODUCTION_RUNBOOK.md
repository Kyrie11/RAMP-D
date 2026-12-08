# Phase7C scoped production — server runbook

目标：在 `final/scoped_v1` 物化冻结数据范围内的监督，**不是**扩大普通 WOMD，不是八项联合训练发布，不修改安全支持。输出目录必须新建；失败保留日志，不修改阈值或哈希来强制通过。已有输出用新版本目录，勿覆盖。以下命令在 bash 中执行。

## 0. 部署与环境

先备份工作树，使用增量补丁 `git apply --check /tmp/RAMP-D_phase7c_scoped_production.patch` 后 `git apply /tmp/RAMP-D_phase7c_scoped_production.patch`；或将完整 ZIP 解压到新目录验证。不要覆盖报告或数据。

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
ORIG="$DATA/phase7c_first_training"
CACHE="$ORIG/factual_2000_1000"
OLD="$ROOT/reports/phase7c_label_completion"
ADV="$ROOT/reports/phase7c_label_advancement"
FIRST="$ROOT/reports/phase7c_first_training"
PREV="$ROOT/reports/phase7c_robust_bridge"
R="$ROOT/reports/phase7c_scoped_production"
FINAL="$DATA/final/scoped_v1"
mkdir -p "$R" "$FINAL"
```

## 1. P1：冻结清单全量生产（优先）

```bash
python scripts/audit_production_round.py --old "$OLD" --new "$ADV" --output "$R/round.json"
python scripts/export_frozen_factual_views.py --cache "$CACHE" --output "$FINAL/factual_views"
```

第二条逐条扫描原始记录，重建完整缓存特征、核对身份、哈希、类别、坐标、速度及有效性，再物化车辆事件。预计原冻结清单 3000 条、接受 1702 (1141/561)，并保留原拒绝记录；以实际元数据为准。不是全 WOMD；Joint 数据仍直接复用原 cache。严格完全一致，不用近似替代；出现 full feature replay mismatch 先上传报错和 cache summary，不改判据。`training.jsonl` 与 `validation.jsonl` 为目标视图，不能作输入。现有事实训练权不变；新增辅助训练未获默认授权。

```bash
IDX="$DATA/phase7c_consolidation/label_index"
python scripts/audit_consolidated_index.py --index "$IDX" --geometry "$DATA/phase7c_closed_loop/derived_2000_1000" --recovery "$DATA/phase7c_task_readiness/mapfree_rejected" --output "$R/index_replay.json"
python scripts/export_four_layer_response.py --source "$ORIG/protocol_h8" --audit-receipt "$ORIG/protocol_h8_audit/summary.json" --output "$FINAL/declared_response"
```

预期既有索引 90927 引用；声明响应 432 runs、216 pairs、2694 episodes，限原协议。索引不升级训练权限。无证据的标签继续缺失。

## 2. P2：实际配对运动与观测

```bash
D="$DATA/phase7c_label_completion"
python scripts/audit_sumo_pair_evidence.py --source "$D/sumo"/train_* --output "$R/sumo_train_replay"
python scripts/audit_sumo_pair_evidence.py --source "$D/sumo"/dev_* --output "$R/sumo_dev_replay"
python scripts/export_sumo_transition_views.py --train "$R/sumo_train_replay" --dev "$R/sumo_dev_replay" --output "$FINAL/sumo_views"
```

仅包含上一轮已有的 A/AA/B 原始运行；若 glob 包含额外重复 pair 应先选择明确清单。预期 7 对、4480 非 Ego 时间区间、24/24 速度阈值上/下穿；不生成资格、认知、真实反事实或连续安全真值。若只有旧 review receipts，可使用 `$OLD/sumo_train_replay` 和 `$OLD/sumo_dev_replay`，仍为 review only；新 raw replay 绑定 min_gap。无需重新启动模拟器。

```bash
python scripts/audit_semantic_visibility.py --source "$ROOT/reports/phase7c_four_layer/carla_visibility" --output "$FINAL/ray_views"
```

预期 24 帧、36665 普通点；检测/遮挡/free-space 标签仍为0。如果原始文件不在此路径，使用实际原始目录，不替换为摘要。

若已有投影配对原始输出，才执行：

```bash
python scripts/export_four_layer_projected.py --source "$DATA/phase7c_four_layer/projected_review/pairs.jsonl" --manifest "$DATA/phase7c_closed_loop/manifest_2000_1000.json" --output "$FINAL/projected_views"
```

仍为声明投影、非真实替代动作；没有原始数据则跳过。真实二维配对/动态检测仍缺，不用直线队列替代。

## 3. P3：有限任务银行及独立 Planner 实验

```bash
python scripts/export_task_bank_views.py --task-dir "$FIRST/scoped/task" --certificates "$ORIG/curved_teacher/certificates.json" --score-receipt "$ROOT/reports/phase7c_four_layer/task_scores/summary.json" --output "$FINAL/task_banks"
```

应有 54 bank、162 candidate；验证 6 positive/10 bank-negative/2 unknown。`certificate_rederived:true` 才表示从匹配的旧证书重新派生，而非新 Native 认证。证书或评分摘要不存在时可暂时不注册本项；切勿用别的证书替换。

可选的声明域 Native 接入试验（不是已在本轮实际执行的测试）：

```bash
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
for rank in cheap base; do
  args=()
  if [[ "$rank" == base ]]; then args=(--factual-run "$OLD/base17"); fi
  python scripts/probe_managed_tube_pipeline.py --source "$PREV/tube_refine" --family 0 --dynamic-family start --ranking "$rank" "${args[@]}" --budget 45 --max-checks 64 --memoize-slabs --output "$R/planner_${rank}" || break
done
```

保留完整独立支持、相同任务和停止预算；核对实际模型调用次数、候选身份、首次认证、任务状态、checks/integrations/time。该接口是自适应搜索，不是固定候选集合的严格排序消融。输出差异不代表统一 REA 已完成。不要用预测概率裁剪独立支持。

## 4. 注册已完成的数据生产

```bash
args=(--factual "$FINAL/factual_views")
for kind in geometry declared sumo ray task projected; do
  case "$kind" in
    geometry) p="$IDX";; declared) p="$FINAL/declared_response";;
    sumo) p="$FINAL/sumo_views";; ray) p="$FINAL/ray_views";;
    task) p="$FINAL/task_banks";; projected) p="$FINAL/projected_views";;
  esac
  # 只注册本轮确实成功重放/生成的源。geometry 还须 index_replay PASS。
  if [[ "$kind" == geometry && ! -f "$R/index_replay.json" ]]; then continue; fi
  if [[ -f "$p/summary.json" ]]; then args+=("--$kind" "$p"); fi
done
python scripts/build_scoped_final_catalog.py "${args[@]}" --output "$FINAL/catalog.json"
```

检查 catalog 的每项权限与源哈希；`full_joint_training_allowed:false`、`physical_authorization:false` 必须保持。目录是版本化监督物化，不是完整统一训练 Dataset，也不复制源缓存。部分新视图仍 review only，没有完整 REA consumer。

## 5. 不阻塞生产的可选诊断

```bash
python scripts/audit_frozen_mode_scorer.py --cache "$CACHE" --fit "$OLD/base17" --epochs 5 --output "$R/frozen_scorer"
# STALE_MANIFEST 指向原已冻结的长历史、独立验证 manifest，不能用普通11帧代替。
python scripts/audit_stale_fixed_cohort.py --manifest "$STALE_MANIFEST" --cache "$CACHE" --fit "$OLD/base17" --cap 300 --seed 7 --output "$R/stale_fixed"
```

两个新诊断仅合成数据回归，尚未在真实服务器缓存运行。仅修改评分头的实验应保持轨迹相同；固定缺测参与者比较含离线 oracle-current，不是在线输入。无需为生产等待两项实验。

```bash
python -m pytest -q tests/test_phase7c_scoped_production.py tests/test_phase7c_label_advancement.py tests/test_phase7c_label_completion.py tests/test_phase7c_response_distribution.py tests/test_phase7c_four_layer.py tests/test_common_factual_feature_contract.py tests/test_phase7c_task_information.py tests/test_learning_pilot.py tests/test_supervision_unrolled.py tests/test_supervision_finalization.py tests/test_incident_response.py
```

优先回传 `factual_views/summary.json`、`catalog.json`、各源 `summary.json`、`index_replay.json`、失败日志（如有）以及两组 Native planner 报告（若执行）。不用上传整个 WOMD 或重复训练所有模型。
