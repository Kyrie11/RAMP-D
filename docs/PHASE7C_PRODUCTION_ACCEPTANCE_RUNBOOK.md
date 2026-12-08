# RAMP-D Phase7C — Production acceptance runbook

本轮不改变原模型默认配置、动态规则时钟或独立验证器。服务器完整原始数据、SUMO/CARLA、Native 未在本地访问。所有 output 使用新路径，不覆盖已生产版本。先保存当前工作树，若有修改不要强行覆盖。

## 0. 部署及变量
```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
python scripts/verify_release.py  # 原版 1031 hashes
# 下载补丁至 /tmp 后：
git apply --check /tmp/RAMP-D_phase7c_production_acceptance.patch
git apply /tmp/RAMP-D_phase7c_production_acceptance.patch
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
ORIG="$DATA/phase7c_first_training"
CACHE="$ORIG/factual_2000_1000"
OLD="$ROOT/reports/phase7c_label_completion"
SC="$ROOT/reports/phase7c_scoped_production"
FIRST="$ROOT/reports/phase7c_first_training"
R="$ROOT/reports/phase7c_production_acceptance"
FINAL="$DATA/final/scoped_v2"
IDX="$DATA/phase7c_consolidation/label_index"
GEOM="$DATA/phase7c_closed_loop/derived_2000_1000"
RECOVERY="$DATA/phase7c_task_readiness/mapfree_rejected"
P="$ORIG/protocol_h8"
A="$ORIG/protocol_h8_audit/summary.json"
RAY="$ROOT/reports/phase7c_four_layer/carla_visibility"
CERT="$ORIG/curved_teacher/certificates.json"
SCORE="$ROOT/reports/phase7c_four_layer/task_scores/summary.json"
mkdir -p "$R" "$FINAL"
```

## 1. 修复 stale 验证清单
先确保 STALE_MANIFEST 指向实际已有清单。新默认检查报告重叠数量及身份；不会无声放行。若新鲜场景>=300，直接使用：
```bash
python scripts/audit_stale_fixed_cohort.py --manifest "$STALE_MANIFEST" --cache "$CACHE" --fit "$OLD/base17" --cap 300 --seed 7 --overlap-policy exclude --output "$R/stale_fixed"
```
若不足300，生成独立官方 validation roster，排除原 Base 全部已登记场景及旧 stale roster（若存在其它用于模型选择的开发清单，可重复 --exclude-manifest）：
```bash
python scripts/build_stale_eval_manifest.py --cache "$CACHE" --exclude-manifest "$STALE_MANIFEST" --validation-limit 600 --max-shards 30 --output "$R/stale_fresh_manifest.json"
python scripts/audit_stale_fixed_cohort.py --manifest "$R/stale_fresh_manifest.json" --cache "$CACHE" --fit "$OLD/base17" --cap 300 --seed 7 --output "$R/stale_fixed_fresh"
```
独立是精确 scenario ID、记录 SHA、源记录位置隔离，不是已证明的地理/家族隔离。300是尝试场景数，实际有效数与无可缺测车辆及几何拒绝均单独报告。若独立数量仍不足，扩大官方 validation shard 扫描或明确降低 cap；不要放开重叠。新 manifest 不准用于 stale 训练。

## 2. 所有现有可物化源（原冻结范围，不扩大普通 WOMD）
```bash
python scripts/export_frozen_factual_views.py --cache "$CACHE" --output "$FINAL/factual_views"
python scripts/audit_consolidated_index.py --index "$IDX" --geometry "$GEOM" --recovery "$RECOVERY" --output "$R/index_replay.json"
python scripts/export_four_layer_response.py --source "$P" --audit-receipt "$A" --output "$FINAL/declared_response"
python scripts/export_sumo_transition_views.py --train "$SC/sumo_train_replay" --dev "$SC/sumo_dev_replay" --output "$FINAL/sumo_views"
python scripts/audit_semantic_visibility.py --source "$RAY" --output "$FINAL/ray_views"
python scripts/export_task_bank_views.py --task-dir "$FIRST/scoped/task" --certificates "$CERT" --score-receipt "$SCORE" --output "$FINAL/task_banks"
python scripts/export_finite_task_views.py --output "$FINAL/finite_task_views"
python scripts/audit_finite_task_signal.py --source "$FINAL/finite_task_views" --output "$R/finite_signal"
```
本地重放已有声明数据、SUMO导出证据、CARLA原始测量、归档任务银行和新增有限Teacher；WOMD全量及服务器原始数学证书未执行。`task_banks` 必须匹配原始证书（此前服务器 SHA a0368a4d361c1b91bef5780d0c73c64a453e8401b3e9e6b948a7235887d9c783），不能拿本地另一份替代。若无证书，先不注册该源；归档重放只供审计。

真实WOMD图像与学习质量另行验证：
```bash
python scripts/visualize_four_layer_factual.py --cache "$CACHE" --plots-per-class 6 --output "$R/factual_visual"
python scripts/audit_factual_task_signals.py --cache "$CACHE" --fit "$OLD/base17" --output "$R/factual_signals"
python scripts/audit_sumo_transition_pilot.py --train "$SC/sumo_train_replay" --dev "$SC/sumo_dev_replay" --output "$R/sumo_transition"
```

## 3. 可选：补足二维响应 pilot（需要 SUMO/netconvert/TraCI）
尚未在本地真实运行。保留所有源日志，出现碰撞、teleport、重复、未解释 actor 缺失、A/AA 不一致即拒绝；零效应保留，不按结果挑样。不同距离/延迟用于改变机制，仅改变种子不保证独立；当前只做最小先验 pilot，不足以开放大规模训练。
```bash
D="$DATA/phase7c_production_acceptance"
mkdir -p "$D/crossing"
python scripts/probe_sumo_crossing_intervention.py --seed 211 --distance 18 --steps 200 --delay 0 --extra 30 --output "$D/crossing/train_211"
python scripts/probe_sumo_crossing_intervention.py --seed 223 --distance 22 --steps 200 --delay 0 --extra 50 --output "$D/crossing/train_223"
python scripts/probe_sumo_crossing_intervention.py --seed 307 --distance 27 --steps 200 --delay 0 --extra 40 --output "$D/crossing/dev_307"
python scripts/export_sumo_crossing_views.py --train "$D/crossing/train_211" "$D/crossing/train_223" --dev "$D/crossing/dev_307" --output "$FINAL/crossing"
```
只有真实运行和重放通过后才增加 --crossing。该标签仅是采样二维几何和配对运动，不是法律资格或连续安全。

## 4. Catalog + 独立逐源质量审计
仅加入成功生产的源；factual是当前catalog必选项。如果 v1 已完整生产，可直接审计 v1，不重复生成。
```bash
python scripts/build_scoped_final_catalog.py --factual "$FINAL/factual_views" --geometry "$IDX" --declared "$FINAL/declared_response" --sumo "$FINAL/sumo_views" --ray "$FINAL/ray_views" --task "$FINAL/task_banks" --finite "$FINAL/finite_task_views" --output "$FINAL/catalog.json"
python scripts/audit_scoped_release.py --catalog "$FINAL/catalog.json" --geometry-raw "$GEOM" --recovery-raw "$RECOVERY" --protocol-source "$P" --protocol-audit "$A" --sumo-train "$SC/sumo_train_replay" --sumo-dev "$SC/sumo_dev_replay" --ray-source "$RAY" --task-source "$FIRST/scoped/task" --certificates "$CERT" --score-receipt "$SCORE" --output "$R/quality.json"
```
若有已成功的 projected source，catalog 加 `--projected "$FINAL/projected_views"`，审计加 `--projected-source "$L/projected_review/pairs.jsonl" --projected-manifest "$EM"`（L、EM按真实原始来源设置）。crossing通过后catalog加 `--crossing "$FINAL/crossing"`，审计根据原始路径重放。审计也支持逐源 `--declared ...`、`--sumo ...` 等，不要求 catalog 已存在。缺少可选输入时明示 integrity-only，不能视为独立原始验证。

## 5. 回归
```bash
python -m pytest -q tests/test_phase7c_production_acceptance.py tests/test_phase7c_scoped_production.py tests/test_phase7c_label_advancement.py tests/test_phase7c_label_completion.py tests/test_phase7c_four_layer.py tests/test_phase7c_response_distribution.py
```
本地更广关联回归144项通过。最终数据为 scoped_v2，不是完整联合训练或安全授权。下一次上传各源 summary.json、catalog.json、quality.json、stale summary、新2D原始 trace/summary 与图像，尤其缺失/失败报告。不要用修改阈值、删除重叠或把 UNKNOWN 变成负例的方式取得 PASS。
