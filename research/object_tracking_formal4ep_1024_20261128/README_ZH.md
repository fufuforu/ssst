# 八卡四 epoch 完整训练（2026-11-28）

用户决定先完成完整训练，观察匹配能力能否逐渐学会。显式使用
`--skip-short-quality-gate`，不以128步短训的匹配、Birth、PSNR或Admission质量作为正式训练的准入条件。
保留真实样本GPU preflight、非有限loss/梯度检测、防重复提交和源文件SHA校验。
原短训FAILED收据不修改。模型fresh初始化，不加载短训权重；Omega/SAM等原定冻结预训练部分保留。

已知K，1024 Token/帧、16 GS/Token、100对象槽位；四帧完整BPTT，不截断场景。
8119训练窗口/1189场景，1625验证窗口/312场景；global batch8，1015更新/epoch，4 epoch共4060更新。
bootstrap沿原正式配方：hold1015更新，在3045更新结束；匹配损失、理解warmup、Admission和学习率配方保留。
仅最后一次更新保存checkpoint，保存后做一次正式验证；TensorBoard保留训练曲线。
TensorBoard沿用6008服务，正式run为formal。环境、权重、数据及历史收据为显式共享依赖，不上传GitHub。

运行：`python submit_formal.py`。脚本用排他锁和提交收据防重复；提交后只做一次调度核对。

已提交88226；提交时一次快照为PENDING、8 GPU，尚无分配节点，也未验证正式GPU更新。
这是提交时记录，不是实时状态。代码快照不包含数据manifest、共享环境、模型权重、审计文件及历史收据；部署依赖原服务器的显式路径。SOURCE_SHA256SUMS为服务器运行快照的校验清单。
