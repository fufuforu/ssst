# ExplicitID + GS-aware：最终基线代码审阅入口

这是2026-12-05提交的最终组合：**可训练显式身份关联 + Gaussian-aware OME因果场景更新**。它不是此前使用原MOTIP身份decoder的GS-aware版本。本目录保存实际训练/评测代码快照，权重、数据、缓存、optimizer和训练图像不在上传范围。

从[代码阅读与讨论指南](CODE_REVIEW_GUIDE.md)开始。若网页端只方便读取一个链接，可先读[核心代码合集](CORE_CODE_BUNDLE.md)，再沿原始文件链接核对。

## 执行入口

| 内容 | 文件 |
|---|---|
| 实验配置与固定阈值政策 | [EXPERIMENT.json](training/EXPERIMENT.json)、[Config](training/source/streamid/config.py) |
| 真正的8卡训练与GPU前置检查 | [train_distilled.py](training/source/streamid/train_distilled.py) |
| 模型构造、RGB逐帧推理、ID分配后OME更新 | [model.py](training/source/streamid/model.py) |
| 显式ID训练损失和因果GT监督 | [explicit_identity.py](training/source/streamid/explicit_identity.py) |
| 历史ID原型、六统计量NEW门控、冲突处理 | [explicit_runtime.py](training/source/streamid/explicit_runtime.py) |
| 多对一匹配、sigmoid mask监督、teacher-forced场景路由 | [losses.py](training/source/streamid/losses.py) |
| 对象query、特征与membership | [objects.py](training/source/streamid/objects.py) |
| GS-aware双向历史更新 | [ome.py](training/source/streamid/ome.py) |
| 有效中心及Gaussian Group Encoder | [gaussian_geometry.py](training/source/streamid/gaussian_geometry.py) |
| GS重建、独立相机/深度头及固定教师 | [reconstruction.py](training/source/streamid/reconstruction.py)、[distilled_backbone.py](training/source/streamid/distilled_backbone.py) |
| 完整训练step、梯度隔离及日志 | [training.py](training/source/streamid/training.py) |
| A2去重、alpha归一化及最终像素竞争 | [rendering.py](training/source/streamid/rendering.py) |
| 双模式1860评测 | [evaluate.py](evaluation/evaluate.py)、[selected_metrics.py](evaluation/selected_metrics.py) |

## 本轮固定设置

Fresh seed42，8337训练窗口，2Context+2Novel，8卡4090，4epoch4172更新。固定原始StreamVGGT教师，训练学生相机/深度头、重建、对象、显式ID和OME。没有加载旧实验训练权重。checkpoint每250步保存，训练期间不做固定窗口中途验证；结束后1625内部验证和1860正式评测。

**NEW阈值0.18864953517913818在这轮训练前已固定。** 训练诊断、内部验证和正式评测使用同值，不安排本轮训练后校准。数值来源是此前独立ExplicitID头的训练内校准诊断，不能称为未经选择的标准MOT阈值。该硬阈值不参与反向传播；门控由现有概率损失学习，阈值不会自动保证NEW识别良好。

显式ID损失 = NLL + existing关联loss + 0.5 balanced NEW BCE，外乘lambda_id=0.1。同GT的多个query允许共享监督word；跨帧历史严格早于当前帧。自由推理完全使用预测历史，旧ID冲突只保留最高分者，失败者NEW，不取第二候选、不回收ID。

## 协议与状态的解释

正式协议是用户选定的**近似S2GS v4**，原SIU3R1860窗口，主结果All6=2Context+4Novel；同时报告Context2/Novel4和Online/FinalScene。Online首帧用当时前缀场景与类别票；FinalScene用读完两帧的最终场景回渲。Novel预测在两模式中一致。它不是S2GS作者精确实现。

T-SR不是正确跟踪率：按GT对象选一个固定预测ID，可跨GT重复使用，不要求类别一致，也不要求每帧IoU达标；只检查该预测mask在GT可见帧里非空。T-mIoU另选类别兼容ID，二者不共享映射。

提交作业：GPU短测89454 → afterok训练89455 → afterok正式评测89456，均8卡4090。[提交收据](training/SUBMISSION.json)中的PENDING是提交时快照，不是实时状态。本次发布不查询或修改作业，也不声称组合模型已经完成或改善性能。CPU检查见训练和评测目录中的VALIDATION文件；GPU是否通过应以服务器新收据核实。

[此前三组独立模型的结果](reference_results/STANDALONE_MODELS.json)仅作为背景，不能当作本组合模型的结果。[旧MOTIP基线](../streamvggt_a2causal_20261204/README.md)和[原GS-aware版](../streamvggt_a2causal_gsaware_20261204/README.md)仍保留在本分支供源码对照。

## 运行边界

这是集群源码快照，绝对路径保留用于审计；外部运行需映射数据、固定teacher、SAM、LPIPS资产、Python环境和预编译renderer。训练/评测模型源码逐文件相同。继承的`identity.py`包含原MOTIP实现，是fresh投影初始化与对照依赖；实际身份模块在`Model.__init__`中替换为`ExplicitIdentity`，不能仅因看到原文件就认定运行了Hungarian。

## LPIPS资产修复（2026-12-05）

原短测89451在step0初始化LPIPS时失败：实验独立TORCH_HOME没有VGG16资产，触发联网下载并被计算节点拒绝。尚无训练更新；旧待依赖89452/89453已取消。现已硬链接已有的SHA固定VGG16到正确缓存位置；禁止网络的原版LPIPS CPU初始化、前向与输入梯度检查通过。preflight/train脚本启动前校验VGG16和LPIPS线性权重SHA。模型源码、损失、固定NEW阈值和4172步预算不变。新作业89454→89455→89456，GPU是否通过仍须服务器收据核实。相关文件：[资产固定](training/LOCAL_PERCEPTUAL_WEIGHTS.json)、[校验入口](training/verify_local_assets.py)、[离线检查](training/OFFLINE_LPIPS_CPU_VALIDATION.json)、[修复说明](training/RECOVERY_89451.json)。
