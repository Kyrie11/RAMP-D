# Phase7BC task — server runbook

开发版本仍为 `1.0.0.dev0`。在全新目录解压 ZIP。所有本次报告、日志和构建产物放在 `reports/phase7bc_task/`。各脚本拒绝覆盖已有输出目录；重复运行请另建子目录。历史输入路径保持只读。

```bash
conda activate mfrp
R="$PWD/reports/phase7bc_task"
mkdir -p "$R"
set -o pipefail
python scripts/verify_release.py | tee "$R/release_integrity.log"
REPORT_DIR="$R/learning_regression" bash scripts/validate_learning_pilot.sh
REPORT_DIR="$R/cleanup_regression" bash scripts/validate_cleanup_regression.sh
```

## 1. 事实模型：仅复验候选，不重新训练基础模型

```bash
C=/actual/path/factual_external
RUN=/actual/path/local_radial_17
for seed in 7 17 27; do
  python scripts/probe_start_residual.py --cache "$C" --run "$RUN" \
    --output "$R/start_${seed}" --epochs 5 --seed "$seed" --time-adapter \
    | tee "$R/start_${seed}.log"
done
```

同一个基础权重，仅改变 adapter seed；295 场景已经用于开发诊断，不作为最终测试。原冻结模型保留。比较真实启动 ADE、静止 ADE、联合轨迹启动 AP、低速 ADE、减速 AP、NLL。不要只以独立读出 AP 选择。`--map-query` 可另行对照，不默认开启。

## 2. 原标记权重复算及隔离时间/类别梯度

```bash
D=/actual/path/to/previous/reports
python scripts/audit_marked_weights.py --archives "$D/marked_7.zip" "$D/marked_17.zip" "$D/marked_27.zip" \
  --decoupled --epochs 15 --output "$R/marked_replay" | tee "$R/marked_replay.log"
python scripts/run_occupancy_interval.py --epochs 15 --seed 7 --output "$R/occupancy_interval" | tee "$R/occupancy_interval.log"
```

检查 27 个权重重放误差（本地最大 1.2e-7），时间边缘不被类别梯度改变。对直接占用与概率区间几何同时报告 BCE、变化 AP、接触准确率和路径 ADE；不能把占用概率当作连续安全约束。

## 3. 异构信息与真正的公共前缀不确定性

```bash
for seed in 7 17 27; do
  python scripts/run_temporal_uncertainty.py --epochs 8 --seed "$seed" \
    --output "$R/temporal_${seed}" | tee "$R/temporal_${seed}.log"
done
python scripts/check_protocol_ambiguity.py --output "$R/ack_ambiguity" | tee "$R/ack_ambiguity.log"
```

独立组合等待、ACK 和逐车释放延迟。训练 16 步放行，shift 同时改变持续时间、清空和部分延迟配置；是严格外推压力测试而非单变量消融。Event 的真实歧义另由独立初始 ACK 延迟 0/2/5/8 验证，期望 216 个歧义窗口。必须保留概率分布及 UNKNOWN；不能要求推断不可观测的真实世界。对 awareness 重点返回 discordance_accuracy、discordance_Brier 和总体 BCE/AP。当前仅声明模型训练域。

## 4. 原始地图与消息

```bash
python scripts/check_public_map_context.py --manifest "$C/manifest.json" --limit 50 --output "$R/map_sidecar"
python scripts/audit_delivery_collection.py --zero "$D/approach_0.zip" --half "$D/approach_0.5.zip" --full "$D/approach_1.zip" \
  --manifest "$C/manifest.json" --output "$R/approach_source_audit.json"
python scripts/audit_late_detection.py --pairs "$D/approach_0.zip" --output "$R/late_detection"
```

若该 C manifest 不包含旧 approach 的源场景，请使用对应原始生成 manifest，而不是放宽哈希检查。地图候选不等于真实车道归属，日志信号保持 UNKNOWN。`--closest-map-crop` 是新 cache 的可选裁剪算子；不要替换旧模型匹配缓存并宣称复现。

## 5. 任务、关键世界和部分连续余量

```bash
python scripts/run_task_commitment_game.py --output "$R/task_game"
python scripts/run_partial_margin_teacher.py --output "$R/partial_margin"
python scripts/run_finite_commitment_reference.py --output "$R/old_commitment"
```

期望 early 可行、late 不可行、late_common 可行；早晚信息条件 ICG 参考 -2/+1 s；约束覆盖两种最小集合，每个覆盖 A 和 B 两类限制。缩减支持仅用于候选，不取代完整验证。部分碰撞余量：32 组、30,720 pair-slabs、最小轴向间距 1 m；不是完整物理 Margin。

## 6. Native 与真实仿真（仍阻塞）

```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release 2>&1 | tee "$R/native_config.log"
cmake --build "$R/native_build" -j4 2>&1 | tee "$R/native_build.log"
export A5_NATIVE_BUILD_DIR="$R/native_build"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
ctest --test-dir "$R/native_build" --output-on-failure | tee "$R/ctest.log"
```

MPFR/GMP 必须为真实开发库；不能伪造 header 或换成未经验证后端。下一阶段需真实 SUMO/CARLA 同一资源 polygon、逐车 footprint、实际执行读回及连续清场证据；本包不声称已运行这些仿真。所有真实/完整形式化训练授权保持关闭。

返回以上各子目录的 summary、replay、任务 policy/replay、native 日志；无需重复上传全量原始数据，除非用于独立绑定或新测试。
