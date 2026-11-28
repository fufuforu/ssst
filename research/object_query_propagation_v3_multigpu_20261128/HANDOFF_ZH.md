# V3八卡验证交接

已提交88270，单节点8 GPU，3090/4090分区，global batch8、每卡1完整四帧窗口。调度快照见SUBMISSION_STATUS.json。28项CPU测试通过，含2-rank gloo缺失梯度同步、ZeRO AdamW更新和参数一致性。GPU首步/同步/显存尚未验证，不把RUNNING/PENDING当作通过。

独立目录复用V3原配置和模型/监督源码，仅新增b2.multigpu_probe。两次优化更新对应loss schedule索引101与2000；不声称已训练2000步。每rank记录前向/loss/反向/同步/AdamW分阶段峰值及优化器状态大小；汇总到probe/COMPLETE.json。若失败，检查probe/FAILED_rankN.json及logs/multigpu-88270.err，不因排队或缺少结果重复提交。

没有正式训练或自动续跑链，不修改B2。TensorBoard通过6009服务的multigpu_probe run展示。此次提交后一次状态核对即停止轮询，等用户通知再检查结果；若用户明确要求本轮等待则继续。
