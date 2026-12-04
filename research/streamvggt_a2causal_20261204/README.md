# StreamVGGT A2-Causal Baseline：完整代码审阅入口

本版本恢复A2已经验证的理解监督/后处理，保留StreamVGGT流式重建与MOTIP，并将Context RGB与全局mask改为因果累积场景渲染。本轮不加入OME，不进行模块独立消融。旧Baseline All6为21.678dB / .7117 / 14.90% / 10.88% / 67.21%，并非本版本结果。

## 直接阅读这些文件

| 目的 | 代码 |
|---|---|
| 实验配置与实现选择 | [EXPERIMENT.json](training/EXPERIMENT.json)、[详细交接](training/HANDOFF_ZH.md) |
| 真实八卡训练入口 | [train_distilled.py](training/source/streamid/train_distilled.py) |
| SAM初始化、Adapter图像memory、独立sigmoid | [objects.py](training/source/streamid/objects.py) |
| A2 source支持多对一匹配、正负分类、local mask | [losses.py](training/source/streamid/losses.py) |
| Alpha归一化、同GS同ID max路由、NMS、竞争与void | [rendering.py](training/source/streamid/rendering.py) |
| 当前帧先去重、再MOTIP关联、在线累积渲染 | [model.py](training/source/streamid/model.py) |
| 多query同GT Word训练与原推理Hungarian | [identity.py](training/source/streamid/identity.py) |
| 因果RGB、Local/Global mask与梯度隔离 | [training.py](training/source/streamid/training.py) |
| Online与Final Scene正式双模式All6 | [evaluate.py](evaluation/evaluate.py) |
| 正确性测试 | [validate_cpu.py](training/validate_cpu.py)、[协议测试](evaluation/validate_protocol.py) |
| 原始A2参考函数 | [loss](a2_reference/tokengs/models/unified_query_loss.py)、[NMS](a2_reference/tokengs/models/unified_query_nms.py)、[assembly](a2_reference/scripts/export_object_locus_v3_set_official.py) |

两个source目录分别对应服务器训练/评测的独立快照，内容一致。仓库包含继承的历史辅助脚本，实际执行入口以上表及sbatch为准。

## 实现要点

- SAM-source purity>=0.5多对一；每GT的正query均值计权，全部负query均值合计0.1。Fallback无真实source时按未匹配负样本处理，unsupported GT单独记录。A2两Stuff seed固定类别角色。
- query独立sigmoid，无query-wise softmax、无额外no-object乘法；membership仍来自anchor源像素的Adapter特征，16个Gaussian child共享父membership，本轮未引入child encoder。
- 同一GS上多个query映射同一ID时取max；拼接各帧GS后联合光栅化，除联合alpha一次。不把独立概率当互斥分布，也不把归一化逐帧mask相加。Void由A2候选与竞争规则产生。
- 训练同GT多个query共享ID Word，每个query独立ID CE，历史允许同ID多条特征。推理当前帧先A2 class-aware NMS与竞争面积过滤，再原MOTIP一对一Hungarian。NMS仅看当前帧，不能使用未来Context。
- A2推理：非noobj、类别概率>=.05、mask>=.5、alpha>.05；类内NMS IoU>.7抑制；竞争后面积不足原面积一半则移除且像素留void。移除旧0.5类别门槛与16像素面积门槛。
- 第一Context用GS1，第二Context用GS1+GS2；Novel2训练用最终场景。每帧Local Mask Loss保留，额外因果Global Context Mask Loss从第二帧开始，避免第一帧重复。Novel global mask监督保留。
- 理解mask路径detach GS/view/K；RGB保留重建及Camera/Depth梯度。教师冻结、学生机制、重建、每帧1024×16、2Context+2Novel、数据8337/1625、原LR/AdamW及fresh seed42的4epoch/4172更新均保留。

## 已验证与待验证

[CPU检查收据](training/CPU_VALIDATION.json)包含11项通过：实际A2 loss/NMS/assembly数值对照、负query数量不改变负项总权重、sigmoid/alpha、max聚合梯度、MOTIP重复ID监督与每query梯度、前缀无未来GS/特征、mask隔离与RGB梯度保留、真实Objects与Model.step路径。另有[双模式协议收据](evaluation/CPU_PROTOCOL_VALIDATION.json)。

GPU短测89339 → afterok正式训练89340 → afterok双模式1860评测89341，均8卡3090/4090/A6000。GPU短测包含真实多卡优化、学生头RGB梯度和参数变化、理解隔离、membership梯度、checkpoint往返、cache一致性，以及8个真实All6窗口两种评测路径。GPU短测必须成功，正式训练才启动。本上传不宣称GPU短测/正式训练已经完成，不宣称新版本性能改善。

## 正式评测

相同1860窗口、2Context+4Novel，每种渲染方式分别报告Context2/Novel4/All6的PSNR、SSIM、mIoU、T-mIoU、T-SR：

1. Online：每Context使用当时场景前缀与当时类别投票，Novel用最终场景。
2. Final Scene：最终场景渲染全部6视角，与旧Baseline/SIU3R口径对齐。

两模式Novel预测应完全一致。继续使用此前选定的近似S2GS协议v4，不宣称作者精确复现。记录local mask IoU、匹配query分类准确率、有效query数、前景void比例及teacher-forced ID Prediction Accuracy（existing/NEW分别计数），不将后者冒充自由跟踪准确率。

## 文件范围与运行说明

上传完整源码、配置、启动脚本、CPU检查、说明及提交收据；不上传数据集、教师/训练权重、optimizer、缓存、训练图像或凭据。服务器绝对路径保留用于审计，外部运行须映射数据/资产路径和运行环境。原始A2参考目录只提供审阅所需函数，不是完整A2环境。

用户于上传时要求停止并删除旧Baseline、OME-Update(89302)、GS-aware OME(89321)的本地训练目录及权重；旧源码/指标保留小型本地归档，旧GitHub版本仍可查。本A2-Causal不依赖这些旧运行目录，其教师权重、运行环境、原A2测试参考及数据均保留。
