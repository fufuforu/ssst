# Persistent Object Query 独立审查与下一步研究交接

> 给新对话的任务：请先独立核查源码、训练监督、状态路由与评测，而不是接受前一个助手的结论。区分已验证事实、实现中的设计选择和待验证假设。当前三组训练正在运行；默认保留，不重复提交、不改正在执行的源码、不因早期单一指标落后就取消。先提交有代码证据的审查报告，再提出最小改进与验证方案。
>
> 本文是2026-12-12的带时间戳交接快照，不是实时监控。最新具体快照见同目录 `reports/HANDOFF_STATUS_20261212.json`。本次仅补交接文档，没有修改训练代码或作业。

## 1. 研究目标与用户最关心的问题

我们研究在Token-based Gaussian场景表征中，如何持续理解物体，并通过历史Object Query维护物体身份与状态。当前SAM/Superpoint提供观测候选，Explicit ID负责预测已有物体/NEW，Spatial Token/Gaussian由Membership关联到物体。

Persistent Query传播本身不是主要创新；应借鉴GenVIS、DVIS/DVIS++、TrackFormer、MOTR等成熟机制，先建立可靠理解基线，再评估历史三维重建的额外价值。请核验论文与官方代码，不要只按方法名称声称已经复现某种标签分配。

用户特别担心：

1. 不想每次通过全量训练才发现模块无效或工程错误。
2. 也担心小规模目的性窗口的结果无法代表泛化。
3. 过去频繁修补后效果仍差，想查清是机制、监督、特征适应还是实现问题。
4. 现在已允许任务模块联合训练，额外updater是否仍有必要？
5. 如何把成熟视频追踪机制的收益和三维信息收益分开归因？

应以同初始化、同数据、同预算的A/B/C为当前对照，结合身份诊断解释结果。不要靠增加模型容量、修改评测或追加预算掩盖机制问题。

## 2. 源码入口、版本与环境

### 当前正在跑的版本

- 服务器目录：`/space/mawb/persistent_object_joint_1epoch_20261212_v1_retry1`
- GitHub分支：`research/persistent-object-joint-1epoch-20261212-retry1`
- 固定代码commit：`ef7de2200d381a97fe6307d3f23453b97a94fecd`
- [固定commit下完整实验源码](https://github.com/fufuforu/ssst/tree/ef7de2200d381a97fe6307d3f23453b97a94fecd/research/persistent_object_joint_1epoch_20261212_v1_retry1)
- 本次交接文档可能发布在另一个handoff分支；上面commit才是当前运行实现的固定入口。
- 执行代码封存：`CODE_SNAPSHOT.json`，SHA256 `a896869fb1b5503d6bd782fc3a02fa4f3aa48f9ab8b09c70d89df6da2b409034`。
- 可在服务器运行 `python3 verify_snapshot.py` 做只读封存校验。新增交接文档不在原执行封存内，不代表源码被修改。
- Python环境封装入口 `runtime.py`；不要直接用登录节点系统Python执行模型。登录节点CUDA驱动不支持该运行环境，CPU测试中的驱动warning不等于计算节点GPU失败。

网页端若不能访问服务器文件系统，请从上述GitHub读取完整源码，再读取本文附带的状态JSON。大型checkpoint、完整训练日志和全部评测产物未随源码上传，不能声称已检查远端未提供的文件。

### 重要历史位置

| 目录/版本 | 用途与注意事项 |
| --- | --- |
| `/space/mawb/streamvggt_novelcamgrad_multidistill_20261206_v1` | 之前成功的完整联合训练基线来源；89557运行至4172步/4epoch；本轮完整目标来自其 `source/streamid/training.py` |
| `/space/mawb/persistent_object_state_update_20261210_v1` | 初始P0/P1/P2/P3原型和最初交接；不代表当前实现 |
| `/space/mawb/persistent_object_semantic_commit_20261212_v4_retry1` | 本轮任务源码的直接前身，修复语义/提交职责与ID竞争问题；此前仍是冻结旧任务模型的短训 |
| `/space/mawb/persistent_object_joint_1epoch_20261212_v1` | 本轮首次三组八卡门禁；三组局部门禁完成，但总门禁失败，正式训练0步；保留原始证据 |
| `/space/mawb/persistent_object_maintenance_20261212_v1` | 旧文件清理、数据隔离与pipeline审计记录；不据此恢复旧实验 |

## 3. 当前到底是哪三组

| 组别 | 实际实现 | 新增updater参数 | 能回答的问题 |
| --- | --- | ---: | --- |
| A | Fresh P0：逐帧独立A2 SAM/Superpoint Object Query，随后Explicit ID关联 | 0 | 本轮同预算基线 |
| B | P1b式Observation/Persistent解耦，共同q_base直接写回，无额外updater | 0 | 整套persistent机制相对于A是否有效 |
| C | 与B相同，但在q_base后增加gated residual updater | 2,506,753 | 在这套pipeline下额外updater的增量作用 |

A/B可训练参数均为1,642,721,412；C为1,645,228,165。A/B差别包含历史解码、路由、候选/提交和监督对象变化，不能把A/B差值都解释成“多一个历史Query”或“updater效果”。B/C才是额外模块对照，但C还对birth/current readout应用同一个updater，因此B/C不单独隔离“历史更新”这一个作用点，需进一步审查。

这三组不是旧P1a/P1b/P2a/P2b四组。当前只做无3D先验的B/C；P2a/P2b不在本轮运行，P3暂停。

### 初始化与冻结范围：必须准确表述

- 视觉主干是**官方预训练StreamVGGT**，不是泛称VGGT。
- StreamVGGT teacher冻结，eval/no_grad，官方权重校验后只读使用。
- Student camera/depth heads从teacher对应权重复制初始化，参与训练。
- 重建、Object Decoder、Explicit ID、OME等任务模块重新初始化，联合训练。
- **不加载之前89557/B0c训练好的任务权重。** “从零”只指任务模块，绝不是随机初始化整个视觉主干，也不是全量解冻StreamVGGT。
- `Config.isolate_understanding=True`：虽然多个任务模块同时训练，但理解loss仍与重建/相机/深度隔离梯度；不是所有loss对所有参数端到端混合优化。
- Student组LR为主LR的0.1倍；task/reconstruction组主LR相同。AdamW的矩阵参数wd=.05，向量参数wd=0。
- C的residual最后一层weight和bias为0初始化；B/C初始q_base输出一致。共同core初始化哈希已由24个旧GPU rank核对一致。

过去“基线成功训练过”与“本轮重新训练A”并不矛盾：之前成功的是旧完整模型，这里需要相同新初始化、1epoch预算下的公平A。旧五个参考数25.29、0.7967、48.16%、45.40%、84.47%来自历史对话；它们的checkpoint、split、rendering mode和指标口径必须回到原报告核验，不可直接当作本轮A结果。B0c属于旧短训初始化/Explicit-ID关联链路背景，当前没有加载，不能把它写成本轮起点。

## 4. 当前训练与评测协议

- 每组单节点8张RTX4090，global batch=8，8337训练窗口，DistributedSampler seed42、epoch0。
- 一个epoch为1043个optimizer update；分布式补齐7次窗口，共呈现8344条样本，不是增加新训练数据。
- 每窗口Context2 + Novel2；正式生成只读Context RGB，Novel RGB用于独立辅助camera traversal及重建目标，不建立Novel物体状态。
- 每Context帧1024个Spatial Token，每Token16个Gaussians；Context2合计2048 Token、32768 Gaussians。
- 恢复原完整训练目标，不是只训练理解loss的旧短训脚本。`source/streamid/training.py`与原完整模型目标字节一致，SHA256 `de7f8f07264a6c26d413b40da494a07b5cadebb06b1f79423065c98c9879cb7d`。
- 目标包括：local类别/Mask/ID，teacher-forced scene的context/global与Novel Mask，RGB L1/SSIM/分阶段LPIPS、depth consistency、早期opacity/chamfer/visibility、camera/depth distillation。
- 5个RGB render pair、3个depth pair、2个global context mask pair。GT相机不用于正式训练相机前向；具体camera gauge/auxiliary逻辑请核查原源码。
- LR、warmup、LPIPS等调度按1043重新缩放，三组一致；不是旧4epoch调度简单截断到第1epoch。
- ZeRO-1本地Adam状态分片，模型参数复制，手工梯度all-reduce，BF16 autocast；不是默认DDP包装。
- CUDA完整反向含grid_sample，禁用严格确定性算法约束；固定seed/采样/共同初始化不保证跨次运行逐位一致。
- StageA48在0/100/300/500/1043步验证；最终独立holdout12；最后固定3个scene的4/8/16帧因果RGB-only诊断。
- 保留online、final_scene和context2/novel4/all_target6不同scope。训练Novel2而评测novel4是继承的固定协议，切勿混写。
- 多rank分片后按原逐帧/逐物体聚合，不平均rank均值。
- 保存1/100/300/500/750/1000/1043步恢复点，但每组只保留最新成功提交的完整checkpoint；保留全部日志和评测曲线。旧训练目录不清理。
- 数据隔离证据见 `DATA_COMPARABILITY.json`：训练与val、StageA、holdout场景无重叠，StageA与holdout也无重叠。它证明隔离，不证明48/12窗口足够代表全分布。

## 5. Pipeline：A与B/C

### 共同前端

RGB → frozen StreamVGGT teacher特征 → trainable student camera/depth及几何 → reconstruction token/Gaussian生成 → SAM/Superpoint Query初始化 → Object Decoder/类别及Membership。

实际调用入口是 `common.create → JointModel.forward_frame`，不是旧 `ugo_model.py` 中冻结reconstruction的默认forward_frame。`JointModel.train`也覆盖了旧父类强制多个模块eval的行为。审查时必须按运行入口追踪，不能看到旧父类有no_grad就断言当前重建被冻结。

### A：P0

每帧独立生成Object Query → 当前Mask/NMS/像素竞争 → Explicit ID从历史字典预测EXIST或NEW并处理ID竞争 → ObjectMemory/场景记录。没有额外PersistentObjectMemory和历史Query解码。

### B/C：Observation与Persistent两个层次

1. 当前SAM/Superpoint初始化Observation Query，独立读取当前特征，得到原始observation tokens、类别和Membership。
2. PersistentObjectMemory按预测global ID取历史token；同一Object Decoder读取当前特征更新其历史表示。训练历史输入有10% dropout和相对std的.02扰动，GT不决定扰动。
3. `observation_routes`调用Explicit ID：仅有限、有效Thing类别、置信度达标、有非空Membership的候选参加路由。EXIST需通过NEW gate，按实际ID列的分数竞争；没有匈牙利匹配。
4. 同ID多个观测只在与最强当前观测类别一致、mask IoU≥.3时聚合；不一致者退出该组，仍允许发现/恢复。可靠度权重来自预测关联分数，不是GT。
5. 已观测历史：`q_base = 0.5 * weighted_observation + 0.5 * decoded_history`。
6. 新生候选：`q_base = decoded_observation`。
7. B直接输出q_base；C增加`sigmoid(gate) * association_confidence * delta`。当前没有3D先验，spatial和3D reliability为0。
8. 未观测历史token保留原值，并标记为当前无效候选，不能凭投影或历史存在就强制更新。
9. 输出历史readout、当前birth/readout和两个Stuff Query，共享类别/Membership heads。历史与当前readout可能同时参与竞争，靠后续筛选与唯一提交决定谁写回。
10. `GuidedModel.transition`统一处理训练prefix的append_predicted和正式B/C step：真实渲染 → class-aware mask NMS → 像素竞争/面积保留 → 有限收敛的ID竞争 → 预测ID继承或分配新ID → 每ID每帧最多一次commit → scene record/OME。
11. ObjectMemory（ID字典、类别投票）、PersistentObjectMemory（物体token状态）、scene_records（Spatial Token/Gaussian场景）是不同存储，不能混称一个memory。

### 梯度与训练历史

两Context的生成是因果的，第一帧通过预测路径建立历史；runtime memory commit detach并clone。第二帧不会直接通过runtime memory对第一帧做全量BPTT。loss内会把可用历史word重新链接到本clip已发出的、数值完全相同的live token，为ID关联提供梯度；不改变正式路由/历史值。

训练render/global scene使用GT标签生成监督用通道，不能把它当作自由推理的预测scene。请审查teacher-forced scene与runtime scene的差距，以及这种有限跨帧梯度是否满足研究目标。

## 6. 必须分清的四种对应关系与监督

| 对应关系 | 当前实现 | 必须核查 |
| --- | --- | --- |
| Observation ↔ GT Instance | SAM/Superpoint支持区域与purity形成A2多对一标签 | 不应随预测ID/历史分配而改换GT目标 |
| Persistent ↔ 跨帧GT Instance | loss-only SupervisionLedger首次从提交观测的支持标签绑定；已有绑定不随错误关联改写 | 污染状态、不明身份状态、首帧未提交、重新发现如何处理 |
| Observation ↔ Persistent | 正式前向Explicit ID与NEW gate；GT只产生loss目标 | 标签不能选择前向路由、history词表或投影 |
| Persistent ↔ Spatial Token/Gaussian | 类别/实例Mask与Membership/global/Novel渲染监督 | 哪些candidate确实获得有效梯度，哪些被预测筛选提前排除 |

B/C保留原始observation的A2多对一监督，也对输出当前readout保留source支持的语义类别/Mask标签；持久层 `matched_ids`、`rows/cols` 负责唯一身份和scene通道。语义存在性与“本帧谁提交这个ID”分离。

历史当前不可见/未观测不等于No Object：相应历史监督忽略，state保留。历史覆盖GT必须有当前有效观测、正确类别和足够Mask质量；“这个GT以前出现过”不能单独禁止重新发现。

监督权重的实际实现不能只看顶层lambda：`understanding_loss`会平均主readout与observation分支，再组合训练clip ID和production association loss；分支有效样本为空时有零项。应核查A/B/C是否存在有效监督量与隐式权重差异。

## 7. 原问题、已修复项与证据边界

### 之前的源码问题与修复历史

- 历史/当前Query对同一实例重复预测，同ID可能重复写状态：共享transition、候选竞争与memory重复commit保护。
- 历史Query标签可能跟随错误预测换GT：loss-only身份ledger，固定已有历史GT目标。
- 原历史/当前监督混淆，重复当前query容易被当No Object：v4把source语义标签与唯一身份提交分开。
- 原一轮ID抑制后重新assemble，未保留的claim可能再次浮现：改为有限收敛resolve，每轮必须减少稳定有效claim；有反例和随机回归。
- 冻结旧任务模型时新增updater难以适应原表征：本轮用fresh任务联合训练并增加无updater对照，尚不能说已经解决研究效果问题。

### 这次阻塞究竟发生在哪里

旧90796–90798的三组完整八卡三步完成；90799总门禁因B/C自然历史关联为0拒绝放行，90800–90803取消且0步。不是原成功基线训练坏了，也不是A的GPU反向失败。

原压力夹具只注入历史，没有保证当前候选和EXIST决策；刚初始化三步模型没检出足够Thing时不能保证覆盖更新。修复为自然RGB推理检查与独立受控分支contract并行：明确控制测试边界，验证真实decoder/融合/loss/竞争/提交。GT仅用于loss。

受控contract对分类/Mask数值、前向ID决策、query初始化、rasterizer、OME有替身；真实CUDA renderer/OME/全目标反向由旧完整八卡门禁单独覆盖。不能把contract通过说成模型学会自然关联。

29项CPU回归通过，其中人为切断路由必须让contract失败。旧143文件封存与新121个生产Python文件逐字一致后复用旧完整GPU证据。补充90805/90806的B/C各8rank、2048维4层contract成功，90807核验通过，当前正式训练才自动开始。

因此现在已验证：目标代码可执行、指定梯度/同步/恢复/状态不变量能通过相应检查。尚未证明：自然长期关联可靠、全部loss权重公平、状态无污染、性能有效或广泛泛化。

## 8. 当前状态与同预算结果快照

以本次附带 `reports/HANDOFF_STATUS_20261212.json` 的时间为准。作业信息：

| 组别 | 正式作业 | 节点/资源 | 截止快照步数 |
| --- | --- | --- | --- |
| A | 90808 | 14，8×4090 | 146/1043 |
| B | 90809 | 17，8×4090 | 363/1043 |
| C | 90810 | 18，8×4090 | 109/1043 |
| 汇总 | 90811 | CPU，依赖三组成功 | 等待依赖 |

快照时间2026-12-12 13:24（Asia/Shanghai）；三组RUNNING，均有100步checkpoint，无FAILED收据，B另有300步checkpoint/验证。不存在正式完成收据，holdout/长序列最终结果尚未完成，不能引用成最终结果。

同100步、StageA48、online、all_target6，百分比字段已乘100：

| 组别 | mIoU | T-mIoU | T-SR | PSNR | SSIM | LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 24.11% | 20.75% | 86.97% | 19.09 | 0.6369 | 0.6263 |
| B | 26.45% | 18.34% | 77.78% | 19.00 | 0.6367 | 0.6487 |
| C | 22.24% | 16.97% | 85.44% | 19.23 | 0.6410 | 0.6178 |

这些早期结果没有呈现一致的理解收益：B语义mIoU高于A，但T-mIoU/T-SR低于A；C也没有全面胜出。它们只用于提示需要查身份/召回，不足以下结论。

B的300步online为mIoU40.10%、T-mIoU23.44%、T-SR71.65%；不能与A/C的100步横比。该报告语义定义帧284/288，另4帧mIoU未定义，这一分母问题值得审查。

近期每步中位耗时A约17.2秒、B约6.9秒、C约23.6秒。原因未定位；不能直接认为差别由2.5M参数造成。不同节点、GPU互联、CPU绑定、通信、candidate数量/scene路径等均可能影响。此前整体剩余7–9小时是12:49快照估计，不要当作当前剩余时间或完成承诺。

## 9. 指标口径：特别容易误解的地方

必须阅读根目录及evaluation导入路径实际使用的 `selected_metrics.py`、`persistent_diagnostics.py`，不要靠名字猜。

- 当前mIoU是按帧对18个Thing类的IoU再平均，排除void与两个Stuff类，不等同所有20类的全局混淆矩阵mIoU。
- T-mIoU为每GT物体选择跨评测视角一致的预测ID，以其GT可见帧平均IoU、语义类别匹配计分；不是逐帧任意重新匹配的普通Mask IoU。
- T-SR当前实现：先以平均重叠选择一个预测ID，再检查该ID是否在此GT的所有可见帧都有非零预测面积。**不要求每帧达到IoU阈值，也不等同ID准确率或IDF1。** 仅凭T-SR高不能证明身份正确。
- mIoU为None的帧在aggregate中排除，报告另含semantic_defined/undefined_frames；请核查空帧与误检的公平解释。
- T指标按GT物体聚合，RGB按帧；帧/物体分母和split/mode/scope必须同时报告。
- Mask AP为本项目诊断实现，不能未经核对就称为标准COCO AP。Membership质量也要区分rendered mask proxy与token级真值。
- 诊断字段包含duplicate/query pair、same-GT/different-GT ID conflict、ID switch/retention、NEW precision/recall、遮挡保留/重现恢复、Membership mask IoU等。分母为0的None不应当作0错误率或100%成功。
- 最终同时看mIoU/T-mIoU/T-SR、实例召回/Mask AP、真实ID诊断和重建PSNR/SSIM/LPIPS，不做单指标胜负结论。

## 10. 请优先独立审查的风险清单

以下是待证实的审查问题，不是已经判定的bug。每一项请给出具体函数、触发条件、张量形状/梯度/样本与最小反例。

1. **预测候选筛选与监督闭环。** B/C `supervised_frame` 的unique层会跳过无效当前候选，GT通道又来自unique assignment；尽管observation语义/ID有辅助监督，是否导致早期global/Novel理解目标缺失、训练与推理分工不稳？统计有效GT覆盖和各loss的有效实例数，比较A。
2. **重复loss与隐式权重。** 原始observation与updater后当前readout共享语义监督，两层再平均；ID clip loss、生产association loss、全局loss也各有组合。C/B/A的梯度量是否在学习任务上可比，而不只是参数可训练？
3. **历史真的被学到吗？** 自然运行的历史state数、EXIST接受率、observed_states比例、历史winner提交比例、错误关联率是多少？updater非零梯度是否主要来自birth，而不是历史update？受控contract不能替代这一诊断。
4. **IDledger与错误状态污染。** 首次提交的支持标签可靠性、未知history、一个GT多个state、不同GT争同ID、重发现后绑定均要核对。固定GT目标能否阻止前向把错误观测写进历史？候选间类别一致不等于与历史真实类别一致。
5. **q_base和残差是否必要。** .5/.5是固定选择，没有证据证明最佳；C同时修改birth和history，是否将不必要的变换加在原始可靠观测上？联合训练的decoder本身是否足够？
6. **候选召回与NMS/ID竞争。** 逐级记录candidate→discovery dedup→mask NMS→pixel area→ID resolve→commit的损失，尤其不同实例同类重叠、失配后的NEW回退。保证复现原ID浮现反例与一帧唯一提交。
7. **记忆与梯度。** detach、loss reconnect、逐clip reset、history perturbation及2帧训练会不会只学到两帧捷径？4/8/16帧时是否容量/状态质量急剧退化？256 ID不回收的容量风险如何报告？
8. **不可见/重现。** 检查保留的是query、identity vote还是scene record，各自是否被无关观测间接修改；投影或Mask缺失不可等同删除。当前保持存在性而不维护独立learned visibility，是否足够？
9. **训练scene与自由推理scene差距。** teacher-forced标签/ID映射仅应在loss/训练scene；所有runtime候选、ID、状态、投影选择不得读GT。A/B/C的GT通道支持数量和唯一性不同，可能改变OME/global训练难度。
10. **蒸馏与梯度隔离。** student约束、teacher冻结、understanding isolate、辅助Novel camera路径是否仍满足目标？联合训练不等于teacher解冻，也不等于理解loss能调整几何。先验证实际图，不建议直接解除全部隔离。
11. **指标与样本量。** 核对T-SR宽松性、mIoU18/None帧分母、online与final_scene、selected48/holdout12目的性偏差、同scene窗口相关性。不能为改善结果临时改指标；必要时增加并列诊断，保留原口径。
12. **吞吐异常。** A/B参数数相同，C只多约0.15%，但速度差距数倍。先做只读资源/阶段profiling、比较梯度同步与实际走过的计算路径；不能把“B快”当作模块高效的证据。
13. **已有测试覆盖有限。** 新contract控制了多个边界、真实ID loss仅在loss阶段恢复；它能发现工程断路，不能证明自然association calibration、真实多物体遮挡、长期恢复有效。检查是否仍缺少真实数据自然分支验证。

## 11. 下一步改进：按证据选最小动作

默认先让当前相同预算A/B/C继续跑，保留100/300/500/1043曲线；只有确认会使结果无效的工程错误时才讨论中止/修复。不要因为单一100步指标下滑就否定联合适应。

建议按顺序推进：

1. **只读诊断，不先加新网络。** 从已有报告、少量固定RGB序列，建立逐级候选流失、自然history更新率、分类/Mask/ID/unique层有效标签数及梯度来源表。区分语义改进和身份退化。
2. **发现明确错误时做最小修复。** 优先标签分配、损失归一化、合法候选/恢复职责，给出失败反例、CPU回归、真实GPU证据。在新目录/分支完成，不污染当前对照。
3. **如B≥A而C无益，优先简化。** 保留无updater路线；可在独立小诊断中分离birth-only/history-only residual，或检查当前观测直写与固定融合，不必立刻完整一epoch再开多组。
4. **如语义上升但身份差，优先修关联。** 检查NEW阈值校准、历史错误观测污染、同GT多state与跨GT抢ID、当前候选恢复。只用训练/预定校准集合校准，不能用holdout挑阈值。
5. **如自然历史分支长期不触发，先查cold-start。** 当前observation监督是否足够建立有效候选、unique监督是否被预测筛选稀释、loss权重是否无意衰减。不要仅用GT route强行激活后宣称自由推理改善；Oracle必须单独标记。
6. **泛化证据逐级扩大。** 当前48用于定位、12独立holdout用于初筛；下一轮如需更大验证/多seed，先固定选择规则和预算。按scene分组分析不确定性，不能把相关帧当独立样本；12窗口样本小也不能当作最终泛化证明。
7. **P1稳定后再研究P2。** 配对加入有效3D历史投影，并做关闭先验/打乱空间对应的因果对照，其他监督、容量与预算相同。投影只做软先验，不阻断未重建区域、新物体发现或遮挡恢复。
8. **P3继续搁置。** 现有P3不是主动纠错历史scene_records的成熟实现；不要在P1身份/更新未稳定前叠加新Membership纠错或retokenization模块。

## 12. 建议源码阅读顺序

| 文件 | 重点 |
| --- | --- |
| `common.py`, `joint_model.py` | 运行入口、初始化、真正trainable范围、ABC差异 |
| `train_joint.py`, `source/streamid/training.py`, `recipe.py` | 数据/调度/完整目标/同步/有效梯度与保存恢复 |
| `source/streamid/objects.py`, `objects_p0.py`, `persistent_decoder.py` | P0分支、当前/历史解码、birth、q_base与candidate |
| `source/streamid/persistent_state.py` | observation_routes、分数矩阵、同ID多观测一致性、commit |
| `source/streamid/persistent_supervision.py`, `losses.py` | ledger、语义和unique assignment、ignore/negative、ID reconnect与loss权重 |
| `source/streamid/explicit_identity.py`, `explicit_runtime.py` | EXIST/NEW概率、真实词表、训练clip与自由推理差异 |
| `ugo_model.py`, `ugo_model_p0.py`, `id_competition.py` | training prefix/step路由、NMS/assemble/ID收敛、写回 |
| `source/streamid/ome.py`, `rendering.py`, `distilled_backbone.py` | scene_records、Membership、相机/深度/renderer与冻结范围 |
| `persistent_evaluate.py`, `joint_eval.py`, `selected_metrics.py`, `persistent_diagnostics.py` | GT使用边界、聚合、指标定义、诊断和缓存 |
| `history_contract.py`, `contract_gpu.py`, `verify_gates.py`, `tests/` | 受控测试边界、证据复用条件与真实覆盖缺口 |
| `source/streamid/checkpoint_shards.py` | world/arm/config/预算保护，optimizer分片、各rank RNG与offset |

注意：`recipe.py`等表中简写均位于`source/streamid/`，请按实际导入定位。旧脚本和未使用分支可能存在，不能以它们替代真实入口。

## 13. 接手后的操作约束

- 先读 `/space/mawb/AGENTS.md` 与本文，再核对当前作业和最新收据。历史RUNNING和本文步数不能作为实时事实。
- 不重复提交当前作业、不复活旧取消实验，不覆盖代码、checkpoint或结果。所有新改动在独立目录/分支。
- 当前用户已授权的是三组各八卡1epoch；不得自行扩为更多epoch、正式新组或全teacher解冻。
- 已有checkpoint恢复必须保持模型、optimizer、各rank RNG、sampler offset和1043预算；不要默认从头训练。
- 所有写入、缓存、环境、临时目录在`/space/mawb`真实目录树内；`/datapool/mawb`是相同挂载别名，不是另一人的目录。不要写其他目录或用/tmp绕过。
- 提交后仅一次有界接受检查，记录作业号与依赖后停止轮询；用户再次要求检查才读进度。不自动长时间等待训练完成。
- CPU测试、受控GPU测试、真实RGB推理、自然长期身份质量和最终holdout结果是不同证据等级，务必分别表述。

请最终交付：有证据的pipeline问题分级报告、可比性/监督矩阵、哪些风险已排除或仍待证实、最小修复建议和短验证方案，并明确当前结果允许和不允许得出的结论。
