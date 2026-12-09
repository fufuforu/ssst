# 最新有效实验：全冻结89557，新增模块500步

根/space/mawb/reconstruction_guided_understanding_frozen89557_20261208_v1，唯一作业90261，2026-12-08 20:38提交，3090/4090单节点8卡，接收PENDING。已停止轮询，完整GPU门禁与训练尚未核实。

用户最新指令：优先快速验证新增机制，全部原参数冻结。加载原89557 step4172+B0c身份head；不继承90134微调结果。U0零训练原样对照；U1/U2/U3仅objects.history_guidance.*各500步（原预算约12%），同seed42原8337训练窗口顺序，固定500步最终checkpoint，不按正式集挑选或自动延长。四组仍1860评测窗口2Context+4Novel。新模块结构、原A2 Loss和数据协议不变。

原Decoder/Class/Membership/SAM初始化/重建/相机深度/StreamVGGT/GSDecoder/OME/GroupEncoder/B0c全部冻结。冻结不等于no_grad包理解路径：原Decoder与输出头仍对新增模块输入反向。完整CPU模型严格89557+B0c加载、所有原参数冻结、仅新增28个参数张量可训练、冻结原头输入梯度通过，见validation/FULL_FREEZE_CPU.json。CPU结构/生成/监督映射和启动同步测试通过。新GPU三步必须证明仅新增模块变化、全部旧参数无grad/哈希不变；旧微调门禁不可替代。

旧90134按用户范围变更取消，U0最后观察2411步、最后提交2086步，checkpoint/logs保留于旧retry2，不作为新起点。此前90092/90131失败与105迁移日志均保留，不恢复旧作业。Retokenization不变。

流水线：runtime→U1/U2/U3三步→verify→U0直接评测→U1训练500/评测→U2训练500/评测→U3训练500/评测→summary。注意提交脚本旧的通用文字可能提四组训练，实际pipeline.sbatch/common.py/run/U0/COMPLETE明确U0=0；以本交接和SUBMISSION预算映射为准。

每组训练每100步保存新增Objects optimizer各rankRNG，末次step_000500。冻结checkpoint仅新增模块，不写原模型副本。恢复原step/optimizer/RNG，不重复从头训练。检查全部GPU收据和500更新/8rankhash后再审计1860结果与局部候选/Mask/类别可靠性，不能只看ID变化；物理scene聚类，单seed短预算仅探索信号。

先读PROTOCOL_ZH.md、SCOPE_CHANGE.json、validation/FULL_FREEZE_CPU.json和SUBMISSION.json。GitHub沿用U分支及原U发布目录，server_root以本文件为准。最终未产生，不声称完成。用户下一次检查原90261日志、FAILED与阶段收据，不循环等待。
