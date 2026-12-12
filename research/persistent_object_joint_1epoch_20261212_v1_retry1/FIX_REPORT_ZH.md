# 门禁阻塞诊断与修复

## 已确认的问题

旧作业90796/90797/90798已完成三组全模型八卡三步，24个rank均有参数更新、多卡同步、冻结teacher、模型/Adam/RNG恢复和RGB-only因果推理通过收据。但90799的跨组校验失败，90800–90803因此未运行；正式训练仍为0步。

失败条件是 `associated > 0`：B/C各8个rank都读取了1条历史状态，但实际观测关联数全部为0。旧压力夹具只在空memory时插入一条预测特征和预测类别，未保证当前观测是有效Thing，也未控制EXIST/NEW决策。decoder的候选门槛仍包括Thing分类、置信度、非空Membership、有限值和NEW gate。随机任务模型三步后可能没有有效Thing候选，插入历史本身不能保证走到更新分支。旧训练日志第三步A/B/C有效Thing数均为0，与这一启动阶段现象一致。

这是门禁夹具覆盖不足，以及把早期检测/关联能力当作工程准入条件的问题；目前没有证据证明生产更新路径坏了。也不能把“旧GPU作业退出0”当作整个门禁通过。

B/C的持久层唯一匹配第三步为0，但原始Observation分支继续保留A2多对一分类、Mask、ID监督；B/C第三步ID梯度分别约0.08031/0.08021，不能据此声称训练完全无梯度。三步样本也不足以判断模型是否会收敛。

## 修复方式

在独立retry1目录实现 `history_contract.py`：控制测试边界上的Query初始化、分类/Mask投影的输出数值和前向ID决策，调用真正的decoder、q_base融合、updater、persistent loss、ID竞争与状态提交代码。测试中的Rasterizer/OME替身只为提供稳定支持区域；真正CUDA renderer、OME与全目标梯度仍由旧全模型八卡门禁单独覆盖。

受控测试不以自然检测成功为前提，明确验证：

- 两个Observation经EXIST决策聚合，历史q_base改变，历史readout获得实际监督与非零梯度。
- 同一全局ID每帧只提交一次，并实际改变memory的last_seen。
- NEW决策不能覆盖不可见历史；新观测建立另一个ID。
- 无效Observation即便有EXIST决策也不能更新历史。
- 分类、Membership、实际未打桩的Explicit ID loss以及C的residual均有非零梯度。
- B/C零residual初始输出相同；测试不执行optimizer，不改变参数值。

ID决策替身在执行loss前移除，GT只用于loss标签，不进入前向路由。所有替身、合成标签、可见性数值均仅存在于独立测试文件，不导入正式训练。报告逐项列出替身，不能把这一测试称为自然关联成功或训练效果。

增加负向回归：故意让生产路由不返回任何更新组，新的contract必须拒绝。这防止新门禁只是取消了原断言却不再覆盖更新分支。

## 证据复用与正式训练

121个生产Python文件与旧源快照逐字一致，包括训练worker、完整目标、factory、模型、decoder、loss、路由、ID竞争、评测。新CPU校验器先验证旧143文件的源码封存及全部24rank收据，再核对新目录121个生产文件一致。任何生产改动均拒绝复用，要求重新跑完整GPU门禁。

只补跑B/C的八卡、实际2048维/4层Object Decoder受控分支测试；跨组校验要求16份GPU contract全通过后才放行三个正式一epoch训练。旧自然关联数仍如实记录为0，绝不改写成正向结果。若补充测试失败，正式训练继续被阻止。

正式训练仍是A=P0，B=persistent direct q_base，C=B+零输出初始化residual；官方预训练StreamVGGT teacher冻结，student heads及任务模块联合训练，不加载89557/B0c。相同8337窗口、seed42、global batch8、1043 updates和原验证/holdout/长序列协议。没有降低阈值、增加loss、模型容量或训练预算。另修正PLAN里从旧模板遗留的89557初始化说明；实际factory一直未加载该权重。

此前门禁checkpoint已按原协议在恢复验证成功后清理，正式训练从相同fresh初始化开始，不能从门禁三步继续。旧目录与结果不覆盖。
