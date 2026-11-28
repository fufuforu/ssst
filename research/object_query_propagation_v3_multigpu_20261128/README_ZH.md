# V3八卡显存与同步验证

独立目录：/space/mawb/object_query_propagation_v3_multigpu_20261128。
父版本：/space/mawb/object_query_propagation_v3_20261128，已通过单卡真实数据GPU preflight（88265）。只新增多卡验证入口，不更改V3对象机制或B2源码/作业。

申请单节点8张3090/4090，global batch8、每rank一个完整四帧窗口，无梯度累积。1024 Spatial Token/帧、16 GS/Token、100 Object槽、完整BPTT、原8119训练窗口及原配置不变。模型fresh初始化，沿用冻结预训练资产；不加载单卡preflight更新后的权重。

验证入口b2.multigpu_probe复用正式路径的参数分组、分桶梯度平均、缺失梯度处理、ZeRO AdamW状态分片、实际序列loss及全量模型。没有启用新的checkpoint、offload、foreach参数或Token裁剪。因此可先判断既有多卡状态分片能否解决24GB显存问题。

仅两次global优化更新，共16个原manifest窗口，使用GlobalBatchSampler(seed42)的前两个真实global batch。loss schedule索引101与2000分别覆盖早期和LPIPS已开启/理解warmup完成阶段；这是fresh模型的两次更新，不声称已经训练2000步。第二次包含第一步建立的AdamW moment状态。

各rank记录初始化、模型前向、loss前向、反向、梯度同步、optimizer step的allocated/reserved及阶段峰值；包含实际动态Token/GS/对象数量和每rank优化器状态字节。每次更新后核对所有可训练参数的首尾采样值哈希在8个rank一致，并确认采样参数实际变化；这是采样一致性检查，不冒称逐元素全参数比对。条件不同/无Proposal的rank以零本地梯度参与既有同步逻辑。

输出：probe/COMPLETE_rankN.json、probe/updates_rankN.jsonl及probe/COMPLETE.json；失败写FAILED_rankN.json及已完成阶段。没有checkpoint、没有完整验证或自动正式训练提交链。测试不使用PSNR、Birth、Admission等质量门槛，检查有限loss/梯度、优化更新和同步。

TensorBoard事件写tensorboard/probe，通过父V3的6009服务下multigpu_probe独立run展示，不更改B2的6008。只提交本次多卡工程验证。提交后默认一次有界状态核对，不等待/轮询；用户明确要求等待时再继续。
