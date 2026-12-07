# Stage I：Geometry-aware ExplicitID 推理诊断

实验目录：`/space/mawb/geometry_aware_explicitid_stage1_20261205_v1`。

本实验使用独立 ExplicitID step4172，不训练、不修改 checkpoint。当前已完成历史记录审计、实现、CPU边界测试和checkpoint结构核对；GPU补采、固定历史完整排序和内部自由推理通过依赖作业执行。正式1860结果尚未产生，不能将待执行项目当作实测结论。运行状态见 `SUBMISSION.json`，产物状态以各阶段完成收据为准。

## 已有记录中的实测发现

对原512训练窗口逐条读取并保存 SHA256，复用此前生产分配重放确认的冲突组，没有重新推理得到下表。

| 子集 | 有可靠正确历史候选的 Query | 特征Top1命中 | Top1 Recall |
|---|---:|---:|---:|
| 全部可靠Existing | 700 | 696 | 99.4286% |
| 发生冲突 | 117 | 117 | 100% |
| 冲突获胜 | 99 | 99 | 100% |
| 冲突失败 | 18 | 18 | 100% |

总计1740个保留Query，其中1041个当前可靠。另有214个可靠Query的GT此前可见，但没有可靠预测ID；127个此前未见。700个有可靠历史正确候选的Query中，27个被原NEW Gate判NEW。同GT对应多个可靠历史ID的情况有2个Query。未知或不可靠当前匹配699个。

这里“可靠”沿用此前诊断：GT源支持、预测类别正确、局部Mask IoU≥0.5。历史映射只读第一帧，当前Query只读第二帧；多个正确历史ID取最优排名。缺失历史候选不计为排序失败。以上数字不等于自由跟踪准确率：冲突失败者仍会转NEW，严格可靠子集也不代表全部预测。

原记录没有完整cosine列表、membership、anchors或GS，不能从首选概率反推Top2/3/5、MRR、类别分布或几何指标。`EXISTING_RECORD_AUDIT.json`明确列出缺失项。此前218个冲突组、250个失败Query及61个双方可靠对中的8同GT/53不同GT由原结果保留，见原目录 `RESULTS.json` 与 `CONFLICT_LOSERS.csv`，不覆盖。

## 源码与权重兼容性

- 参考提交：`a4f77499bcb30fa861495fa66549828c65d44adf`，GitHub `fufuforu/ssst/research/explicitid_gsaware_final_20261205`。请求指定的源码与评测脚本已通过GitHub连接读取并存入 `reference/`。
- 实际基线源码：`/space/mawb/explicitid_pnew_calibration_step4172_20261205_v1/source`，继承已完成512窗口校准的独立模型。
- checkpoint：`/space/mawb/streamvggt_2view_a2causal_explicitid_20261204_v1/run/checkpoints/step_004172/model.pt`，大小6559512617字节。原文件只读，未复制或覆盖。
- CPU以mmap读取实际checkpoint，确认step4172、856个模型键、配置与参数均无OME。`CHECKPOINT_SCHEMA.json`记录键与形状；GPU loader继续严格核对所有非teacher键，并固定官方teacher权重SHA。
- 新组合模型有OME参数、场景record和重解码路径，禁止作为旧权重载入目标。`SOURCE_COMPATIBILITY.json`记录逐文件差异。
- 新模型只改变副本 `source/streamid/model.py` 的可选推理接入；原始 `objects.py`、`explicit_identity.py`、`explicit_runtime.py`、`identity.py`、重建、渲染均逐字节保留。新增 `production_model.py` 是未经修改的原Model，用于GPU对照。具体差异见 `MODEL_PATCH.diff`。
- `gaussian_geometry.py` 与 `vendor/s2tok` 直接复用参考实现。只调用 `gs_metadata`、`scene_frame`，不实例化GaussianGroupEncoder，不导入OME，不增加任何模型参数。

## 几何实现与开关

`source/streamid/geometry_identity.py`为独立无参数模块，配置位于顶层 `CONFIG.json`，不向checkpoint的Config添加不兼容字段。

| 开关 | 含义 / 默认 |
|---|---|
| geometry_id_enabled | False；G0直接使用原输出 |
| geometry_position_type | anchor / gs |
| geometry_similarity_type | center / overlap |
| geometry_weight | 0；候选cosine加λ乘几何相似度 |
| geometry_bandwidth | 0.1；公共scene radius单位 |
| geometry_membership_threshold | 0.5 |
| geometry_min_tokens | 3；预先固定的可靠支持下限 |

使用现有独立sigmoid membership，阈值以上Token仍以soft membership加权。Anchor保留原世界XYZ；GS用16个实际解码子GS的opacity加权几何中位数，8次Weiszfeld，低opacity采用参考的均匀权重回退。均不中心化或分别缩放对象。

历史预测ID保存所有历史观测的Token位置和membership，不仅保存最近中心。每帧几何张量只存一次，ID记录引用该帧的支持列。所有ID均来自本策略自身预测。场景状态每窗口重置，无淘汰或未来帧读取。

公共场景尺度：截至当前帧的所有历史+当前GS有效中心，按GS opacity mass加权的几何中位数为原点，对最近75% Token计算加权平均半径。Anchor和GS实验均采用这个相同尺度定义。半径floor=1e-4；达到floor的退化场景整行回退。原点只用于尺度诊断，实际对象XYZ不被重写。

Center：累计历史支持的membership加权中心，与当前中心的欧氏距离除公共半径，再使用 `exp(-0.5*(d/bandwidth)^2)`。

Overlap：当前支持Token到历史累计支持的精确最近邻距离，除同一公共半径，再以当前membership加权核响应。只用Current-to-History，分块计算cdist，不硬拒绝低覆盖候选。

当前支持不足、某个候选没有可靠历史支持、无效位置或退化尺度时，整行保持原始特征关联，避免几何不可用候选受到额外惩罚。记录不可用率及每对象支持Token数、总membership、有效质量、中心、RMS尺度。未构造默认伪中心。

## NEW Gate与冲突的保真

先完整调用原 `identity.runtime`，包括历史投影均值原型、cosine、六种统计量、原gate MLP及pNEW。阈值固定 `0.18864953517913818`。只有原pNEW≤阈值的Existing Query进行重排。

联合分数为 `cos + λ*Sgeo`，仍用原训练得到的 `exp(log_scale).clamp(1,100)` 转换为条件Existing softmax。原pNEW与NEW列逐位保留，不把几何融合分数输入gate。冲突仍调用原 `RuntimeTransfer.assign`，分数为 `(1-pNEW)*joint_conditional_probability`，原稳定argmax、冲突败者NEW、空闲ID顺序全部保留。无类别约束、无第二候选重分配、无跨帧Hungarian、无Query抑制。

关闭几何、λ=0和无历史时直接返回原输出字典。原class-aware NMS、像素竞争、Query初始化、分类、membership及重建不变。

## 执行链与参数选择

1. `collect.sbatch`：8×3090，先每rank进行同一RGB clip的小规模GPU测试；原始Model对比disabled、λ=0及G1–G4。disabled/λ0要求ID逐位一致；所有变体要求GS全部属性、anchors、membership、Query、分类、相机、深度及RGB的哈希逐位一致。两Context时首帧ID相同，因此第二帧原gate也必须完全相同。
2. smoke通过后，复用原512选择清单补采缺失信息。每条记录必须与原保存pNEW、首选ID、条件概率、当前可靠GT注释完全一致，否则失败并停止。固定3090以保持原采集架构；不放宽位相等要求来掩盖偏差。
3. `analyze.sbatch`依赖collect成功：CPU固定历史比较G0–G4，λ∈{0,.05,.1,.2,.5,1}，带宽∈{.1,.2}；λ0是共享G0。仅用calibration256按Existing分配正确数、Top1、MRR、较小λ、较小带宽的顺序，为每种几何方法锁定一个非零参数。即使无收益也保留最佳非零对照并标注，不因check或验证结果改参数。
4. `internal.sbatch`依赖analyze成功：128个native-val物理场景，各取一个预先随机选定的2+2窗口。每策略每窗口从空场景按RGB逐帧完整前向，更新自己的预测ID、原型和几何记忆。完全不读取G0历史作为其他策略输入。
5. 内部任务结束运行 `report.py`，生成可读汇总。正式1860未加入本次作业链；后续按内部诊断结果确定是否值得运行具有代表性的最佳策略，与G0成对比较，并保留最终参数锁。

用户确认没有额外内部集，并授权以诊断目的自行选择。native val与正式1860覆盖相同142个场景；只有1个native-val窗口完全无图像重叠。因此本次128窗口是训练场景外的诊断验证，不能声称它与正式1860独立，也不能把后续1860称为无污染的确认性评测。

内部采用现有v4指标定义，但数据天然为Context2+Novel2、All4，明确不冒称Novel4/All6。后续1860才使用正式Context2、Novel4、All6。Online/FinalScene均分别统计。

## GT边界与评测

模型step签名只接受一帧RGB。先完成两个预测步骤，再读取GT标签做诊断。几何、原型、候选和ID更新都不读取GT、Novel RGB、GT深度或GT位姿。数据加载器可能提前读取监督侧数据，但它们不会传给step。

离线GT映射只来自当前时刻之前的已预测观测，纯净且可靠历史ID才进入主TopK分母。不存在历史候选、此前未见、历史污染、同GT多ID、当前未知/不可靠均单独计数。原始gate判NEW的可靠Existing也保留在主诊断分母，但推理遵循原gate。

GT相机仅在全部Context预测完成后请求离线评测的渲染视角，沿用原v4的context-only RMS gauge，不参与场景、身份、几何或参数选择。Novel RGB仅作为RGB指标真值。跨帧不调用Hungarian；frame_loss中的GT匹配只用于预测后的标注。

报告Top1/2/3/5、MRR、正确候选对最高错误候选的cosine margin、特征与几何联合分布、修正/破坏/净修正、类别错误分布、同类不同实例错误、几何不可用率及支持统计。冲突子集固定按G0分组，避免处理效应改变分母。

内部额外报告Existing分配准确率、错误NEW、冲突组/败者、可靠观测上的同GT多预测ID碎片化、预测ID多GT误合并、对象召回、前景Void与预测ID数。所有比率都有计数分母；错误NEW仅指有可靠历史正确候选而分配全新ID。T-SR不视为正确跟踪率。

对象召回定义为Context可见GT中至少有一个可靠保留Query的对象比例；碎片化与误合并只基于可靠局部匹配，不能代表未知Query的真实身份。两帧实验无法充分评价长期遮挡、累计几何污染和尺度漂移。

## 验证与资源记录

已通过 `validate_cpu.py`：disabled/λ0一致、空历史/空Query、固定历史gate与原始输出不可变、缺失支持回退、透明GS、退化尺度、两位置×两度量、阈值边界、历史累计。

已通过 `validate_diagnostics.py`：手工核对TopK/MRR、同GT多历史ID、历史污染排除、历史缺失不算排序失败、冲突赢家、净修正。

CPU实际checkpoint结构读取见 `CHECKPOINT_SCHEMA.json`。GPU严格权重加载、真实渲染、位相等与推理性能尚须看 `run/GPU_SMOKE_rank*.json` 和阶段收据，不能仅凭Slurm RUNNING判定通过。

内部逐窗口记录同步GPU后的两Context step耗时、峰值allocated显存及新增几何张量字节；先warmup，再测量。基线始终先执行，时序与allocator缓存仍是性能对比限制。几何张量字节不包含Python引用对象开销，显存峰值包含renderer临时空间。smoke的计时含CPU哈希与冷启动，不能用作正式性能结论。

坐标诊断记录每帧预测cloud半径、中心、半径比、中心平移和跨帧最近邻残差；这些量同时受可见范围、预测深度和相机误差影响，不能在没有额外证据时将它们全部解释为尺度漂移。未进行每帧或每对象的对齐修复。

所有缓存、临时文件、日志及输出均限制在 `/space/mawb`。不复制数据集、不产生新checkpoint、不改变正在训练的组合模型。原512记录只读哈希固定；SOURCE_SHA256SUMS固定本次作业使用的代码、配置与清单。

## 文件与产物

- `source/streamid/geometry_identity.py`：新无参数几何与候选重排。
- `source/streamid/model.py`：唯一改动的基线模块。
- `loader.py`：保持严格兼容加载，设置既定阈值并挂载独立配置。
- `collect_geometry.py`：真实RGB重放、GPU保真测试、512缺失数据补采。
- `analyze_geometry.py`：因果GT候选诊断、小范围参数搜索、几何统计、联合分布与典型场景图。
- `internal_validate.py`：G0–G4各自完整自由推理及2+2诊断评测。
- `collect.py`：原校准采集文件副本，仅复用其预测后GT匹配函数；不执行其旧main。
- `run/OFFLINE_RESULTS.json`、`PARAMETER_LOCK.json`、`ranking_rows/`：完整固定历史结果与候选级分布。
- `run/OBJECT_GEOMETRY_STATS.json`、`COORDINATE_DIAGNOSTICS.json`：支持与公共坐标诊断。
- `run/INTERNAL_RESULTS.json`、`internal_records/`、`DIAGNOSTIC_REPORT.md`：五组内部验证。
- `run/figures/`：联合特征-几何分布及成功/错误修正的Context RGB、预测mask和3D支持可视化；没有案例的类别不制造示例。

## 结论状态与后续判断

现有证据只能说明严格可靠且历史候选存在时，原始Top1已经很高，而缺失可靠历史、gate NEW和冲突仍可能造成碎片化；尚不能判断几何是否改善整体身份关联。

待分析必须分别回答：改善来自错误匹配、冲突还是碎片化；Anchor或GS谁更好；Center或Overlap是否更适合部分可见；哪些几何误差破坏正确特征关联；收益是否在训练外诊断中稳定。只有Existing准确率、误合并、碎片化、T-mIoU等证据一致才考虑可训练Geometry-aware模块。无收益、只改变T-SR、几何不可用率高或破坏多于修正时，应完整报告负面结果，而不是调整正式集参数。

遵守 `/space/mawb/AGENTS.md`：提交依赖作业后只核对一次调度状态，停止轮询；用户通知完成后继续核查结果，不重复提交。
