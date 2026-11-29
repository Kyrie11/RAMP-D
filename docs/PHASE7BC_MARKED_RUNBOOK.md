# Phase7BC marked — 服务器运行手册
版本 1.0.0.dev0；全部新结果进入 reports/phase7bc_marked。使用新空目录解压发布包，不覆盖旧工程。下列 C/RUN/D/W 路径需替换为实际路径。已存在的输出目录不要复用。

```bash
conda activate mfrp
R="$PWD/reports/phase7bc_marked"
mkdir -p "$R"
set -o pipefail
python scripts/verify_release.py | tee "$R/release_integrity.log"
REPORT_DIR="$R/learning_regression" bash scripts/validate_learning_pilot.sh
REPORT_DIR="$R/cleanup_regression" bash scripts/validate_cleanup_regression.sh
```

## 1. 冻结事实与启动诊断
```bash
C=/actual/path/factual_external
RUN=/actual/path/local_radial_17
python scripts/probe_start_residual.py --cache "$C" --run "$RUN" --output "$R/start_prefix" --epochs 5 --map-query | tee "$R/start_prefix.log"
```
该数据已用于诊断，不是最终测试集；不要根据其表现再筛选最终超参数。检查真实启动/持续静止/其他低速/运动 ADE、FDE、NLL、启动和减速模式投票 AP、独立启动读出 AP。门控仅使用预测前缀，当前≥1m/s 的残差不变。新独立测试需原开发 manifest、独立记录/驾驶家族及原匹配权重；不可混入训练。

## 2. 标记事件/几何占用/信息代理
```bash
for seed in 7 17 27; do
  python scripts/run_marked_pilot.py --output "$R/marked_$seed" --epochs 15 --seed "$seed" | tee "$R/marked_$seed.log"
done
python scripts/run_protocol_awareness.py --output "$R/protocol_awareness" --epochs 15 --seed 7 | tee "$R/protocol_awareness.log"
python scripts/run_finite_commitment_reference.py --output "$R/finite_commitment"
```
公共协议参考是完整声明两假设的强机制对照，不是实际道路 Oracle。必须增加独立交叉 wait/ACK/receipt/反应参数并测试支持不全 UNKNOWN；目前没有跨真实物理验证。标记模型域授权不等同正式八项训练授权。Event/Observation 时间和标记概率分别评价，Occupancy 直接概率与预测几何分别评价。Awareness 必须额外报告 Ego 与他车信息不同的子组。禁止未来实际命令、其他车真实接收、实际轨迹作为在线输入。

## 3. 接收覆盖与原始地图
```bash
D=/actual/path/previous/delivery_0.5/pairs.jsonl
for p in 0 0.5 1; do
  python scripts/run_rule_response.py --pair-input "$D" --recipient-policy route_approach_equipped --recipient-probability "$p" --recipient-seed 7 --limit 50 --steps 60 --output "$R/approach_$p"
done
python scripts/audit_delivery_collection.py --zero "$R/approach_0/pairs.jsonl" --half "$R/approach_0.5/pairs.jsonl" --full "$R/approach_1/pairs.jsonl" --output "$R/approach_audit.json"
python scripts/check_route_hypotheses.py --manifest "$C/manifest.json" --limit 50 --output "$R/route_hypotheses.json"
```
已有配对保持原时钟及路线。接收覆盖以相关且未驶过资源的投影车辆为范围，Ego 的接收由原 spec 保持。新原始地图生成可用 `--manifest "$C/manifest.json" --extend-route --prepend-route --strict-route --recipient-policy route_approach_equipped --recipient-probability .5 --recipient-seed 7 --clock-profile no_ego_delivery --reaction-delay .3 --visual-range 25 --physical-on .8 --physical-off 4 --limit 50 --steps 60 --plots --output "$R/raw_approach"` 替代 pair-input 模式。实际原始字节审计需在服务器传入 `--manifest` 给 audit_delivery_collection。不得强行拼接或以更长路线冒充更长真实标签。

## 4. Native 与物理适配
```bash
cmake -S . -B build_marked_native -DCMAKE_BUILD_TYPE=Release 2>&1 | tee "$R/native_config.log"
cmake --build build_marked_native -j4 2>&1 | tee "$R/native_build.log"
export A5_NATIVE_BUILD_DIR="$PWD/build_marked_native"
export RAMPD_INTERVAL_LIB="$PWD/build_marked_native/librampd_interval.so"
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
ctest --test-dir build_marked_native --output-on-failure | tee "$R/ctest.log"
```
真实 SUMO/CARLA 资源验收仍需同源地图配准、同一共享 polygon、完整 actor roster、实际控制器版本读回、整段清空证据；采样空占用不代表连续空。需要真正连续 SafeTube、公共后继、接受尾策略、rank、同前缀 deadline，才可开放正式 Teacher 监督。
