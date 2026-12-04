# A2-Causal StreamVGGT Baseline 独立实验

用户授权：恢复A2核心理解机制、多对一身份监督、因果累积RGB/Mask渲染，直接验证完整组合；本轮不接OME、不做模块独立消融。保留旧baseline与OME的所有源码、权重和结果。

## 已完成诊断89336

单卡3090，COMPLETED/0:0，5分16秒；8固定窗口、103个All6 GT对象、167个Context GT匹配Thing query。110个分类正确、121个过置信度、53个过原mask面积门、40个最终有效。平均p_GT0.5354，p_no_object0.1528。

小样本自由baseline mIoU10.10/T-mIoU3.61%，单改条件alpha为10.49/3.77%；GT匹配query保留原门控的oracle ID版本21.84/7.65%，再oracle class22.71/7.86%，绕过门控27.38/9.49%。Oracle版本也移除了未匹配FP，不能据此分配纯ID因果贡献。这些均非全量1860新结果；旧全量正式21.678/.7117/14.90/10.88/67.21不变。

完整原始记录：/space/mawb/a2_stream_understanding_parity_audit_20261204_v1/run。

## 实现选择

- SAM-source purity>=0.5多对一，与A2实际训练源码一致。每个被支持GT按其正query均值计权；全部负query均值总权重0.1。不虚构fallback query的source匹配，unsupported GT计数明确记录。
- 保留当前SAM query初始化、2048维query读取Adapter后的StreamVGGT图像特征、原anchor源像素membership特征及16-child共享。
- 独立sigmoid，无query softmax、无(1-p_no_object)乘法；无void特征列，不假设query之和为1。
- A2固定2 Stuff seed角色；21行classifier参数形状/构造顺序保留，Thing只使用18Thing+no-object的19路logits。避免改变其他模块初始化的随机数顺序。
- 同GS同ID多个query取max；各帧GS拼接后只光栅化一次，以整个场景alpha归一化一次。禁止把已归一化的逐帧mask相加。max聚合是流式多对一适配选择，非声称A2原版有global-ID memory。
- 训练所有匹配Thing query共享GT对应word，每正query独立ID CE；Identity decoder、词表和Hungarian分配未变。历史允许同word多条特征。
- 推理严格使用当前帧局部预测去重：A2 class>=.05且非noobj、membership>=.5、alpha>.05、类内NMS IoU>.7抑制、竞争后保留面积>=原面积一半。无16像素门、无.5类别概率门。去重后才送MOTIP1:1分配。NMS不读未来Context。
- 全局panoptic沿用A2候选/类别概率乘mask的竞争/面积移除后留void规则；ID的类别分布采用已有confidence加权投票，保留no-object概率缺额，不再额外乘mask置信度。独立sigmoid无守恒void补质量。
- 训练Context0用GS0，Context1用GS0+GS1，Novel2用最终GS；RGB和全局mask一致。保留每帧local理解loss，额外Global Context mask只在t>0计算，权重1*lambda_mask；第一帧不重复。
- 所有理解mask渲染detach GS、view和K，RGB仍可训练Camera/Depth学生头。Frozen teacher、重建模型、数据8337/1625、2+2训练、原LR/AdamW/4epoch4172步/8卡均保留。新实验fresh seed42，不从旧4172任务头再加训4epoch。
- 最新完整checkpoint提交后才删除旧编号checkpoint；不每step保留。短测3步checkpoint完成8rank往返后自动清理，不影响正式checkpoint。

## 正确性与启动门控

validate_cpu.py直接加载A2原始loss/NMS/assembly函数作数值对照；检查重复query分类权重、sigmoid/alpha、同ID max梯度、MOTIP多对一特征梯度和推理唯一ID、前缀无未来GS、历史membership梯度、mask对GS/view/K隔离而RGB梯度保留、实际Object模块前向与无未来特征影响。

正式评测validate_protocol.py调用实际render_sample，验证Context场景大小[GS1,GS1+GS2]、第一帧class vote不读未来、Final Scene全部视角、两模式Novel完全一致。

GPU preflight：原3步8卡优化/梯度同步/CameraDepth初始等价/RGB梯度/学生参数实际变化/teacher无梯度/各initializer梯度/checkpoint8rank往返/cache一致性/8窗口原内部验证；新增真实理解到重建/学生零梯度、membership实际有梯度、每rank一窗口真实1860 adapter的Online+Final Scene All6评测路径。全部退出成功后才由afterok依赖启动正式训练。

## 两套正式评测

独立目录 /space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1 。同一1860窗口、相同预测Context相机与Context-only Novel gauge，不用Novel RGB/标签生成预测。Online当前Context用历史前缀和当时ID类别投票，Novel最终场景；Final Scene最终场景及最终类别投票渲染全部6视角。各自Context2/Novel4/All6；Novel输出断言一致。

仍用之前选定的近似S2GS协议v4，不宣称作者精确复现。逐窗口保存双模式硬标签与SHA、分类/mask/ID原始计数、前景void像素计数。局部IoU/分类准确率按正query聚合；ID准确率明确标记GT匹配、teacher-forced历史的ID Prediction Accuracy，另分existing/NEW，不当自由跟踪准确率；自由身份效果看T-mIoU/T-SR。前景void按像素聚合。

## 接手

先读SUBMISSION.json与状态收据。提交后仅一次有界调度核对，停止轮询；不能因旧快照PENDING/RUNNING重提。GPU正确性是否通过以preflight/COMPLETE.json和8rank收据为准，正式结果以run/COMPLETE.json为准。

## 已提交

GPU短测89339 → afterok正式训练89340 → afterok双模式1860评测89341；每项8卡，任意3090/4090/A6000节点。一次调度核对：

```
89341|PENDING||gres/gpu:8|(Dependency)
89340|PENDING||gres/gpu:8|(Dependency)
89339|PENDING||gres/gpu:8|(Priority)
```

这不是GPU前向通过收据。已停止轮询，用户通知完成后再检查。
