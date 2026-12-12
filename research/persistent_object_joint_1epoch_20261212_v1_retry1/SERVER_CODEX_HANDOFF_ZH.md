# retry1 门禁修复交接

当前独立目录 /space/mawb/persistent_object_joint_1epoch_20261212_v1_retry1。
先读 FIX_REPORT_ZH.md 和 README.md。用户授权检查并修复旧总门禁阻塞，已获授权三组八卡一epoch预算不变。

旧90796–90798全模型三步检查完成，但90799因历史关联未触发失败；90800–90803自动取消且0步。旧证据根目录 /space/mawb/persistent_object_joint_1epoch_20261212_v1；原提交记录与源码封存见 provenance/。不要重提旧任务，也不要把旧GPU退出0说成总门禁已通过。

新工作流只补B/C的受控GPU decoder/update测试，每组八张4090、实际object_dim2048、object_layers4。用独立测试替身控制分类/Mask前向数值与EXIST/NEW决策，调用真实融合、loss、竞争和提交，验证历史readout及updater梯度。Rasterizer/OME在该夹具中为替身；真实实现仍由旧完整GPU门禁验证。GT只参与loss，正式训练不导入测试模块。任何夹具结果不能作为自然推理效果。

verify_gates.py读取旧全模型24rank收据并验证旧全部封存文件，比较121个生产Python源码逐字一致，读取新16份GPU contract，保留旧自然历史关联为0的事实。任一失败不得放行。生产实现如修改必须重跑完整GPU门禁。

提交编号及唯一一次有界调度核对见 SUBMISSION.json/SCHEDULER_ACCEPTANCE.txt。依赖链：B/C补充门禁 → CPU跨证据核对 → A/B/C各八卡正式训练 → CPU汇总。Formal仍为1043次更新，从fresh共同初始化开始。官方预训练StreamVGGT teacher冻结，student heads和全部任务模块联合训练；不加载89557/B0c。StageA48曲线、独立holdout12、4/8/16帧诊断保留。

所有旧源文件/结果保持原样。正式训练checkpoint若存在则恢复optimizer/RNG/offset，不默认从头重跑。遵守 /space/mawb/AGENTS.md：提交后仅一次有界核对，停止轮询；用户通知检查后再读实际进展。RUNNING不能当作GPU通过。
