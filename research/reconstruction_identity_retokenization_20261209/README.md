# 当前待跑实验联合入口：90244 + 90261

本入口对应用户指定的两个待跑作业：**90244 Object-aware Retokenization** 与 **90261 Reconstruction-guided Understanding（重建帮助理解，U0–U3）**。本次有界调度核对二者均为 PENDING / Priority，均等待3090/4090单节点8卡；尚无正式训练/评测结果。排队状态只代表核对时刻。

## 给网页端 GPT

请先读 [两个模块核心源码全文合订本](CORE_IMPLEMENTATIONS.md)，再读下方协议及完整源码。合订本嵌入实际源码，不是方法摘要；含源码路径和SHA256。两模块是独立实验，尚未接入同一模型或联合训练。

> 请读取本页和CORE_IMPLEMENTATIONS.md，讨论作业90244的Object-aware Retokenization与作业90261的Reconstruction-guided Understanding。请分析重建历史如何帮助当前理解、身份/Membership如何帮助重新表征，以及未来连接两模块时的因果性、错误传播和冻结梯度路径。明确区分已实现机制、CPU验证、待执行GPU验证和未得到的质量结果。不要把旧RIA已完成结果当作90261的实验成绩，也不要假设两模块已联合运行。

|项目|90244：Object-aware Retokenization|90261：Reconstruction-guided Understanding|
|---|---|---|
|实际目录|object_aware_retokenization_frozen_89557_20261208_retry3|reconstruction_guided_understanding_frozen89557_20261208_v1|
|方向|预测物体身份与Membership帮助重新组织空间表征|历史预测场景重建帮助当前理解的Refinement / Completion / Generation|
|初始化|原89557 step4172|原89557 step4172 + 已训练B0c身份head|
|训练范围|仅ome.fusion.*、ome.anchor_query.*；全部原参数冻结|仅objects.history_guidance.*；全部原参数及B0c冻结|
|训练预算|R0/R1为0，R2/R3各4172更新|U0为0，U1/U2/U3各500更新|
|训练 / 评测|2Context+2Novel / 原1860窗口2Context+4Novel|相同窗口协议；固定500步末次权重，不自动延长|
|反向|冻结Gaussian Decoder与Renderer保留新Token输入梯度|冻结理解Decoder/Class/Membership保留新增模块输入梯度|
|独立性|不接入RIA或90261模块|不接入Retokenization；scene_records为唯一持久场景记忆|
|当前证据|源码、协议和验证记录，完整GPU门禁及训练结果待执行|源码、协议和CPU验证记录，完整GPU门禁及训练结果待执行|

## 实际代码与协议

### 90244

- [完整源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/)，[核心网络retokenization.py](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/retokenization.py)
- [加载与冻结frozen_common.py](../object_aware_retokenization_frozen_89557_20261208_retry3/frozen_common.py)，[训练train_frozen.py](../object_aware_retokenization_frozen_89557_20261208_retry3/train_frozen.py)
- [协议](../object_aware_retokenization_frozen_89557_20261208_retry3/PROTOCOL_ZH.md)，[提交记录90244](../object_aware_retokenization_frozen_89557_20261208_retry3/SUBMISSION.json)，[快照哈希](../object_aware_retokenization_frozen_89557_20261208_retry3/PUBLICATION_MANIFEST.json)

### 90261

- [完整源码](../reconstruction_guided_understanding_frozen89557_20261208_v1/source/streamid/)，[核心网络history_understanding.py](../reconstruction_guided_understanding_frozen89557_20261208_v1/source/streamid/history_understanding.py)
- [场景接入ugo_model.py](../reconstruction_guided_understanding_frozen89557_20261208_v1/ugo_model.py)，[理解分支objects.py](../reconstruction_guided_understanding_frozen89557_20261208_v1/source/streamid/objects.py)
- [初始化与冻结common.py](../reconstruction_guided_understanding_frozen89557_20261208_v1/common.py)，[训练train.py](../reconstruction_guided_understanding_frozen89557_20261208_v1/train.py)，[评测evaluate.py](../reconstruction_guided_understanding_frozen89557_20261208_v1/evaluate.py)
- [协议](../reconstruction_guided_understanding_frozen89557_20261208_v1/PROTOCOL_ZH.md)，[中文交接](../reconstruction_guided_understanding_frozen89557_20261208_v1/HANDOFF_ZH.md)，[提交记录90261](../reconstruction_guided_understanding_frozen89557_20261208_v1/SUBMISSION.json)，[快照哈希](../reconstruction_guided_understanding_frozen89557_20261208_v1/PUBLICATION_MANIFEST.json)

## 版本更正与历史参考

本分支初次提交b19557c把“重建帮助理解”误对应为较早的RIA身份关联实验；该版本只正确覆盖90244，没有覆盖90261。本次更正以90261实际调度WorkDir和封存源码为依据，新增其完整源码并替换本入口和实现合订本。原实验源码未修改。

[旧RIA及其已审计结果](../ria_20261207_v1/evaluation/run/REVIEWED_RESULTS_ZH.md)保留作历史参考：RIA改身份关联，90261改理解查询，二者不能混称。90261使用RIA的B0c身份head作为冻结初始化，并不代表采用RIA的重建身份关联增强或继承其质量结论。

导出不含权重、数据或环境。若网页端GPT不能访问仓库，请直接上传合订本与本页，或联合讨论包。只提供目录链接不保证会话自动读取全部文件。
