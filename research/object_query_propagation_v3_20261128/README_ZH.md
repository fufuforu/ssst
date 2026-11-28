# Object Query Propagation V3（2026-11-28）

本目录是独立实现，父版本为 `/space/mawb/object_tracking_formal4ep_1024_20261128`。B2正式作业88226不受本实验影响。

设计及论文/代码对应见 [DESIGN_ZH.md](DESIGN_ZH.md)。统一Object Decoder处理历史Query和当前Proposal；visibility-gated residual更新历史，learned birth独立接纳新Query；保持100槽位、1024 Spatial Token×16 GS、四帧完整BPTT。没有Affinity MLP、推理Hungarian或对象GRU Fusion；Semantic Token的原GRU保留。GT对应仅在criterion中传播，不进入State或实际接纳决策。已绑定历史不再匹配；未接纳的Proposal照常获得发现和理解监督，未建立有效Query的目标允许后续重发现。

## 源码导航

- `b2/model.py`：流式步骤、统一Memory关联和Spatial Admission。
- `b2/objects.py`：SAM/预测几何初始化、Self/Cross Attention Object Decoder、可见性门控及独立Birth。
- `b2/supervision.py`：newborn-only Hungarian、监督身份账本、发现/重复Birth/身份统计。
- `b2/memory_losses.py`：固定身份的场景/Proposal理解损失；不可见历史类别不变背景。
- `b2/admission.py`：同一槽位内的几何冗余；无需Candidate-to-Persistent ID Mapping。
- `b2/preflight.py`：两个真实场景、全宽四帧前反向、两次完整AdamW、末帧到首帧梯度、无GT推理/状态恢复、官方指标及TensorBoard事件检查。
- `b2/evaluate.py`：保留PSNR/SSIM/LPIPS、深度、semantic mIoU、instance AP、panoptic PQ/SQ/RQ和ID switches，新增发现/重复Birth/身份一致性指标。
- `CONFIG_NOTES.json`：仅为父配置溯源而保留的旧机制参数，V3不读取其匹配/Bootstrap/短训质量阈值。

## 验证与运行

`CPU_TESTS.log`、`CPU_VALIDATION.json`记录结构/监督测试；`ISOLATION_AUDIT.json`校验父B2未改动、重建支撑源码一致及manifest一致。GPU结果以 `preflight/COMPLETE.json` 为准；提交/RUNNING不代表GPU通过。不存在COMPLETE时不宣称已完成GPU验证。

运行 `python submit_preflight.py` 只提交一次单卡A6000工程验证，两个原manifest样本来自scene0000_00与scene0000_01。源码SHA检查、防重复提交和失败收据开启。不因Precision/Recall、PSNR、Birth或Admission比例低而失败；非有限数值、梯度断开、真实推理或指标管线异常才是工程失败。自然前向的历史传播覆盖情况单独记录；若fresh模型未产生Birth，不伪称自然历史分支已验证，另用真实Proposal特征建立显式fixture检查四帧Query BPTT及出视野保留。此fixture不改变训练/推理算法、阈值或GT路由。

没有自动正式训练提交器。`b2.train`保留多卡训练代码并使用V3机制，未来显式启动正式训练时必须提供本版本通过的真实GPU preflight收据。本次不验证八卡同步或训练质量，也不从B2/短训加载任务权重。

TensorBoard事件在 `tensorboard/preflight`。可运行 `bash start_tensorboard.sh` 打开独立6009服务；原B2的6008服务不改动。

## 解释边界

学习抑制重复不等于初始化时保证零重复；100槽满时拒绝新Query并记录overflow，不删除历史。visibility的硬门仅判断预测中心是否在视锥，遮挡靠学习门控，不能当作精确遮挡检测。历史Query的持久ID由槽位继承；语义身份是否正确另外由渲染实例一致性及ID switches评价。Discovery/Birth的TP使用Proposal支持mask的GT归属审计，不把强制Hungarian分配本身当成功发现。自然前向与控制fixture分别报告。
