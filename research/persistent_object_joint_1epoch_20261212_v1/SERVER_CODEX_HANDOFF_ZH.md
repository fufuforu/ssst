# 2026-12-12 三组八卡联合训练交接

用户明确授权 A/B/C 三组各八卡训练1epoch，优先节点14、17、18。机制与可比性请先读 README.md、EXPERIMENT.json、DATA_COMPARABILITY.json；提交编号和当前唯一一次调度核对见 SUBMISSION.json。

独立路径 /space/mawb/persistent_object_joint_1epoch_20261212_v1；旧实验、checkpoint 和结果均不覆盖。源实现来自 persistent_object_semantic_commit_20261212_v4_retry1，原完整训练目标来自 streamvggt_novelcamgrad_multidistill_20261206_v1。保留原视频机制、唯一ID提交收敛修复、语义监督与状态提交分离；新增无 updater 对照和全任务梯度前向。

正式训练从公共新初始化开始，不接着门禁三步训练；所有门禁通过后自动启动。官方 teacher 保持冻结，其他原模型参数全部训练。B/C 共用固定 q_base；C 多一个零输出初始化的 residual updater。P2/P3 不加入本次三组。

门禁使用实际完整目标，三个更新时序分别取一 epoch 的开始、中间和结束，以覆盖 LPIPS 开启等条件。checkpoint 门禁会故意修改参数、Adam moment、各 RNG 后恢复验证。每 rank 再做 RGB-only 两帧和16帧推理；B/C 另有预测生成的历史状态压力夹具，若 fresh 模型只预测 Stuff，可注入一条预测 feature/预测 class 的历史状态来覆盖历史分支；它独立标记，不是正式结果、不是 GT Oracle。CPU 汇总要求 B/C 实际关联分支至少被一次观测触发，否则拒绝正式训练。

CPU回归27项已通过，覆盖原状态/语义/竞争回归、ABC共同初始化、BC初始输出一致、完整前向梯度、updater梯度、epoch预算、sharded checkpoint与版本保护。GPU门禁是否通过必须读 gates/*/COMPLETE.json 和 ALL_GATES_PASSED.json，不能从 RUNNING 或 CPU 测试推断。

训练一个 epoch=1043 updates，8337窗口，global batch8，padding7；固定 manifest/sampler/seed，48目的性验证和12独立holdout，与训练场景均无重叠。共享完整重建与理解目标；保留冻结 teacher 的几何特征，不从随机视觉模型重训。schedule独立缩放为1epoch。原四epoch baseline报数不能直接作为本次公平A组结果；必须等A也完成相同预算。

B-C 是 updater 增量对照，A-B 有额外 persistent 路由和监督变化，不能把所有差值解释为单个 updater 效果。一 epoch 用来诊断联合适应与机制问题，不足以证明最终收敛或大范围泛化。不能为使某组正向而改变评测协议、容量或预算。

提交后按 /space/mawb/AGENTS.md 只做一次有界调度核对，随后停止轮询。用户再次“检查一下”时再查作业/日志/收据。不要重复提交；正式训练若已有 checkpoint，脚本恢复相同 optimizer、各 rank RNG、epoch offset 和预算。不得把 gate 参数当正式训练初始化。

结果：evaluation/{A,B,C}_step{000,100,300,500,1043}_stageA.json；最终 holdout 与 sequences；runs/*/COMPLETE.json；reports/METRICS.csv。中途只保留最新 committed checkpoint，保留完整曲线和日志。汇总失败时先诊断实际异常，不在未授权情况下改训练预算重跑。
