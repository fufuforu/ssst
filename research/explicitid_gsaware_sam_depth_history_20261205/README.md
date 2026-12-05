# 下一版：ExplicitID + GS-aware + 纯SAM Query + Depth/History

**代码已实现并通过CPU验证；未提交训练/评测作业，无本版训练权重或性能结论。** 这是独立fresh训练版本。服务器旧实验未改动；不兼容旧任务checkpoint的严格加载。

网页端GPT可从[完整实现说明](training/HANDOFF_ZH.md)和[核心代码合集](CORE_CODE_BUNDLE.md)开始，再沿原文件阅读。

| 改动 | 实际文件 |
|---|---|
| 默认超参数/固定NEW阈值 | [config.py](training/source/streamid/config.py) |
| 纯SAM区域池化+两个Stuff；删除固定100槽补位 | [objects.py](training/source/streamid/objects.py) |
| 区分真实SAM与未覆盖区域聚类来源 | [a2_superpoints.py](training/source/streamid/a2_superpoints.py) |
| 渲染深度一致性及因果历史对 | [additional_supervision.py](training/source/streamid/additional_supervision.py) |
| 训练总loss、历史Context回渲与梯度审计 | [training.py](training/source/streamid/training.py) |
| ExplicitID/GS-aware模型与前缀快照 | [model.py](training/source/streamid/model.py)、[ome.py](training/source/streamid/ome.py) |
| 独立预测相机及AnySplat式对齐 | [evaluation_cameras.py](training/source/streamid/evaluation_cameras.py) |
| 内部验证/正式六视角双模式评测 | [evaluation.py](training/source/streamid/evaluation.py)、[evaluate.py](evaluation/evaluate.py) |
| 真正8卡训练及3步GPU前置检查入口 | [train_distilled.py](training/source/streamid/train_distilled.py) |
| 新版实际训练/评测路径CPU测试 | [validate_next_cpu.py](training/validate_next_cpu.py)、[验证收据](training/NEXT_CPU_VALIDATION.json) |

Thing Query只来自SAM区域；未覆盖区域XYZRGB聚类保留GS覆盖，但不生成对象Query。无SAM时仅两个Stuff。逐帧注意力后才padding，不引入未来帧影响。池化网络和Stuff种子可训练。

新增深度监督使用detach的**当前学生Context深度**，按固定教师depth confidence取最高30%有效参考像素，再按alpha过滤；渲染值为gsplat期望相机z深度。使用相对MSE，初始权重0.1。历史监督对每次更新后的场景回渲所有此前Context，用RGB L1/SSIM/计划LPIPS与同样深度项约束；历史项权重0.5。2Context时新增一次scene[1]→view[0]。原Online前缀快照不替换，语义梯度隔离保持。权重是初始设置，未经训练选优。

ExplicitID固定NEW阈值0.18864953517913818在训练前设定，无本轮训练后校准。GS-aware同ID更新、A2去重、每帧1024×16 GS和原训练预算保留。默认8337训练窗口、2Context+2Novel、4epoch/4172步、8卡；脚本预置4090，**没有提交**。日志默认仅JSONL。

内部和正式评测均沿用89459诊断的“现有因果学生预测相机+AnySplat式对齐”：场景只用Context；另用Context先、Novel后RGB遍历backbone，仅保留相机/K，禁止Novel更新GS/ID/OME；保留原Context相机/K。首相机对齐后使用Context有符号平移均值比，退化时失败。**未加载AnySplat权重，也未替换训练相机头。评测使用Novel RGB估计相机**，与旧GT-gauge相机条件不同。

1860样本、PSNR/SSIM/mIoU/T-mIoU/T-SR、Online/FinalScene、All6主范围均沿用近似S2GS v4；[指标源码](evaluation/selected_metrics.py)逐字未改。[协议检查](evaluation/CPU_PROTOCOL_VALIDATION.json)核对固定pair list、首样本数据audit和训练/评测源码一致性。不是S2GS精确复现。

CPU验收覆盖真实train step反向/optimizer、每个新增项的重建/OME梯度和理解隔离、可变Query/无SAM、内部和正式评测入口、GT相机置NaN仍可运行、辅助前向不改场景与ID、OME原契约。CUDA rasterizer、真实SAM与8卡训练尚未验证；CPU解析渲染不能证明GPU显存或训练质量。

这是服务器源码快照，外部运行需映射数据/环境/教师/SAM/LPIPS/renderer路径；不含权重、数据、缓存或optimizer。`source/streamid/tests/`及其他历史辅助入口为继承档案，本版验收与启动入口以上表及HANDOFF为准。

给网页GPT的建议：先按RGB→几何→SAM/Stuff Query→ExplicitID→GS-aware OME→渲染→各loss解释数据和梯度流，再审查新增深度目标的stop-gradient、历史回渲是否正确用更新后的场景、以及预测相机评测的额外RGB条件。请区分实现事实、CPU证据和仍待GPU验证的假设。
