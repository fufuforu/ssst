# V4交接

用户提出固定100可学习Object Queries，与更新后的Anchor Tokens交互；Token概率广播16子GS并渲染mask，Query分类，更新后的同一组Query传播下一帧。已独立实现，设计和限制见README_ZH.md。

17项CPU测试通过，源码快照source_snapshot.tar.gz和SOURCE_SHA256SUMS已保存。父V3源码、重建/颜色Decoder、Spatial初始化和数据读取支撑保持，B2/V3作业未改动。V4不含对象Proposal或硬Birth接纳，GT只在criterion绑定。默认保留理解/几何梯度隔离，开关有测试。

已提交真实数据GPU preflight 88311，按用户更新指令改为单张3090/4090（原作业88311直接更换分区，无重复提交）；一次调度快照见SUBMISSION_STATUS.json。GPU结果尚未核实，不把RUNNING/PENDING当通过。两个真实窗口、两次AdamW、完整四帧与初值梯度、概率归一化和16子GS一致、无GT推理/状态恢复及原全景指标均由b2.preflight检查。

查看preflight/COMPLETE.json或FAILED.json及logs/preflight-88311.err，不重复提交，不覆盖旧收据。没有正式训练或自动续跑。事件接入6009下learned_slots_v4，6008不变。提交后已停止轮询，用户通知后检查；用户若明确要求等待，则按该次指令继续。
