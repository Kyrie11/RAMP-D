# Production acceptance — scope and measured results

用户目标：标签生产优先，学习和部署验收分别保留。四层监督和八损失不变。原1017→1031发布之后本轮新增生产审计、fresh stale roster、有限安全等待Teacher、二维SUMO pilot。没有修改默认预测、动态规则、Master Planner、Native。上传的服务器报告只有 frozen_scorer、index_replay、round、SUMO receipt、Cheap/Base planner；未提供 scoped_v1 的实际 factual_views/declared_response/sumo_views/task_banks/catalog 或 stale manifest。故以下范围不得扩大解释。

## Stale fix
原代码在 cap 前对整个 validation roster 检查与 Base records + excluded_validation_records 重叠；新默认仍拒绝但给出原因，显式 exclude 或构造新官方验证。按 scenario ID、SHA及源记录位置隔离，训练拒绝 evaluation-only roster。固定共同可缺测对象、同一真值、报告当前状态误差和 CA/CV/离线oracle-current。合成真实PyTorch前向回归通过，用户服务器具体重叠身份未知。

## 计算和覆盖（实际本地）
- 声明协议432运行重新生成，与历史三份source哈希一致；48,384 h8窗口。216对/2,694 episode/5,756 risk steps，均MOVE，最长4风险步，无自然删失。训练144对、1800 episode；验证72对、894 episode。完整时域59.5s；非Ego入区训练864/验证432，退出862/432；命令变更2016/982（逐臂时刻累计）。声明机制不是人类真值。
- SUMO 7对已导出证据重放，minGap绑定7/7；3840/640非Ego运动区间，22/2次速度上穿、22/2次下穿，19/3采样入区、16/2退出；无负净间距采样点，资格0。未重新运行原始模拟器。训练seed131/137、验证149，只有一个独立验证家族。新跑条件转移结果：固定规则/paired residual 自由滚动0.410238/0.224806m，配对0.203855/0.217553m，occupancy error 1.2422%/0.4658%。Ridge配对0.337757m。未升级默认。
- CARLA 24/24语义及普通原始帧重放，36665点；A、AA各32目标命中，B零目标/520遮挡物命中；1静态家族。检测、遮挡、自由空间、真实awareness标签均0。射线不等于检测。
- 历史数学候选银行54组/162候选；验证6个有正例组、10有限银行不可行、2 UNKNOWN，12正例margin分量，3 fixed deadline。归档绑定及重派生银行通过；服务器原证书缺失，certificate_rederived=false。不得称连续证书新验证。
- 新有限安全等待/路由Teacher：已存在的240声明家族(180/60)完整物化4964公共信息单元(3720/1244)，独立中点细网格DP复核。2287已知有限强制等待端点，3024共同option起始区间。general_deferral=null，physical_margin=null。独立不是外部真实世界验证；只在此完整声明类精确。
- 有限Teacher实际训练25 epoch，train180/dev60家族，AP .890097 vs prior .450161，Brier .128427 vs .247714，deadline MAE .936547s vs constant 1.538193s；283/560 overestimate。结构答案误差0，不部署网络，不把该训练视为八损失联合授权。
- WOMD上一轮真实60场景1106/1106首次采样重放；本轮未收到1702接受场景的物化文件，不声称全量完成。90,927引用最新服务器replay通过，3000请求场景；仅引用重放，不是独立几何真值或训练授权。原始速度与路径速度分开。
- 新二维SUMO捕获/导出：原始A/AA/B同前缀、帧时钟、车辆ID和footprint，真实net junction polygon。无真实SUMO本地运行，synthetic测试非数据覆盖。未实现复杂重入、真实局部观测似然和一般连续数学Teacher。

## 学习和规划证据
冻结轨迹评分 (561 val): Base ADE .36048061, oracle .33264533, NLL 2.17170715; NLL-only .35855216/2.17167974; NLL+MQ .35813355/2.17169857。oracle固定；微小排序空间，不改变默认。原CPU辅助全模型退化。Cheap与Base同任务digest，4/4声明世界完成，23checks/61integrations，19.83/22.18秒；Base实际2 encoder calls、7候选、21模式，无learned variant选中。单任务不能外推。旧finite bank影子结构/learned均36 checks，固定42；非live Native重验。所有生产源仍保留原权限。真实部署须有完整支持、严格同前缀任务及固定预算收益。

## 四维验收
计算通过不推出机制覆盖、学习增益或规划增益。事实、几何、声明、SUMO、射线、银行和有限Teacher分别使用独立源重放；缺失报告、UNKNOWN及越界权限显式保留。全量表示冻结/admitted roster，非全部原始WOMD或无限反事实。新增 audit_scoped_release.py 可校验catalog和逐源语义、输出缺源清单。没有共同支持裁剪，full_joint_training_allowed=false、formal_sc=false、physical_authorization=false。144项关联测试通过，未运行Native或真实2D模拟。图像：SUMO实际回放、有限Teacher图和CARLA命中，WOMD真实图需服务器缓存重跑。
