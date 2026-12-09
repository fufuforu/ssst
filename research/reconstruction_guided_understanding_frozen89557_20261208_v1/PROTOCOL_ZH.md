# U系列冻结89557：仅训练新增历史重建辅助理解模块

用户最新指令覆盖此前解冻Query Decoder/Class/Membership的方案。本阶段从原始89557 step4172加载重建/理解/相机深度/OME，严格载入RIA B0c身份head，全部原参数冻结，仅新增objects.history_guidance.*可训练。不能继承已取消90134的U0微调结果。

U0为89557+B0c冻结原样对照，0更新；U1/U2/U3分别只训练新增Refinement/Completion/Generation模块，各500步固定短预算（原4172步的约12%，不要求完整epoch）、8337窗口、2Context+2Novel、seed42、8rankbatch8。评测四组均原1860窗口2Context+4Novel。身份、原QueryDecoder、ClassHead、MembershipHead、SAM初始化、重建、GSDecoder、StreamVGGT、相机深度、原OME/GroupEncoder全部参数不更新。新增参数从相同seed初始化，三步预检不作为正式起点。

冻结原参数不等于在理解Decoder/Classifier/Membership外围使用no_grad：U3生成Query输入原Decoder仍须经过它向新增生成模块反向；U1残差在Class/Membership之前，二者冻结但保留对输入的导数。GPU三步检查必须证明仅新增参数更新、全部原参数无grad/前后hash不变、真实RGB自由推理及checkpoint回读通过。U0不做三步训练，因为无可训练参数。

U1/U2/U3结构、历史scene_records唯一记忆、因果读取上一时刻预测场景、软回渲可靠性、当前支持生成/去重/NMS/竞争/冻结B0c分配均沿已有实现。没有Oracle、没有Retokenization、没有新Loss，不使用GT相机/深度/实例推理。原A2分类/BCE/Dice、ID和Novel/global mask监督及原权重不变。固定模块对输入的梯度保留，冻结几何导致的RGB/depth等常数不做无效反向，不添加新监督来强行训练。

原90134已按最新范围取消，最后观察U0约2411步，已提交2086步；旧目录checkpoint/logs保留但不得作为冻结实验初始化。原微调对照结果不算当前U0。此前90092启动竞争和90131动态文档封存修复保留，新的独立目录重新执行GPU门禁，不把旧微调门禁当全冻结验证。

指标、固定数据来源、局部候选/Mask/类别可靠性、遗漏/碎片化/误合并、IDExisting/NEW P/R、Online/FinalContext/Novel/All6质量、LPIPS和真实step显存时延不变。主要比较U1-U0、U2-U1、U3-U2，U0无需训练是本阶段纯新增模块实验的正确冻结基线；不能再将本方案称为同预算理解分支继续训练。单seed两Context不推断长程效果。

资源仅3090/4090单节点8卡，一条流水线保证四组同硬件，不改Retokenization作业。提交后一次有界接收核对停止轮询，GPU和训练状态按真实收据确认。最终结果完成审核后同步同GitHub分支，不发布未完成成绩。

RIA B0/B0c权重和来源、负面报告与清理收据保持；使用本任务reference/B0c.pt，SHA7535af376f2678c0a6ba12eb795362f0fac9d0de9090b5d21bc5645793db51f2。原共享模型/数据/环境只读，所有输出/cache/tmp写独立根。旧微调协议仅作为历史记录保存在reference/PREVIOUS_FINETUNE_PROTOCOL.md。

最新短预算决定：目的为快速验证机制，不自动延长训练、不按正式集挑选checkpoint；U1-U3各500步共同采样/学习率计划，U0零训练。数据仍原8337窗口定义，按seed42同一采样顺序取前500个8rank更新；评测仍1860窗口以保持协议一致。只根据最终500步结果报告正负证据。
