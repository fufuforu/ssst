# RIA 与 Object-aware Retokenization：联合代码阅读入口

这个目录把两个方向放在**同一 GitHub 分支、同一份讨论上下文**中，方便网页端 GPT 同时阅读具体实现、监督与实验依据。两套实验代码仍分别保留自己的运行目录；本次是文档与代码发布整合，**没有把两模块接进同一个模型，也没有宣称联合实验完成**。

## 网页端 GPT 从这里开始

1. 阅读本页，明确当前版本和证据边界。
2. 阅读 [两个模块的具体实现（单文件）](CORE_IMPLEMENTATIONS.md)。它逐字嵌入两边关键源码，并附路径与SHA256，方便一次获取两套实现；不只是方法摘要。
3. 按需阅读完整 [RIA 源码](../ria_20261207_v1/source/streamid/) 和 [Retokenization 源码](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/)。两套完整依赖源码、训练和评测驱动均在此分支。
4. 讨论结果时先读 [RIA 已完成结果的独立审计](../ria_20261207_v1/evaluation/run/REVIEWED_RESULTS_ZH.md)。Retokenization 仍在等待正式实验，不把其协议或单元测试当质量结果。

可复制给网页端 GPT 的提问：

> 请先读取这个联合入口和 CORE_IMPLEMENTATIONS.md，再按链接查看 RIA 的 ria_identity.py / ria_common.py，以及 Retokenization 的 retokenization.py / frozen_common.py / train_frozen.py。请结合 RIA 的已审计结果和 Retokenization 的未完成状态，与我讨论重建如何帮助理解、物体身份如何帮助三维记忆维护，以及两模块未来如何连接。分析时请明确区分实际已实现内容、已有证据、尚未验证的假设和建议；不要假设两个模块已经联合训练或评测。

## 两个方向与执行位置

|项目|RIA：Reconstruction-aware Identity Association|Object-aware Retokenization|
|---|---|---|
|方向|重建/Spatial Token/Child GS → 身份关联与 NEW 判断|预测物体身份/Membership → 空间Token容量、Anchor及特征重新组织|
|因果执行位置|局部重建/A2 → RIA身份分配 → 原OME|局部重建/A2 → 原Explicit ID → 对已有物体重新表征，替换原OME实际更新路径|
|场景状态|直接读取scene_records，不建第二套空间历史|替换可靠已观测物体的历史/当前表征，保留新物体/Stuff/不可靠成员|
|训练范围|只训练身份模块；B0c为相同训练预算的语义继续训练对照|原89557全部冻结；仅新增ome.fusion.*及ome.anchor_query.*训练，冻结Decoder/Renderer保留输入梯度|
|共同来源|89557 step4172；同原预测相机及扫描窗口评测协议|89557 step4172；同原预测相机及扫描窗口评测协议|
|训练/评测长度|2Context+2Novel / 2Context+4Novel，1860评测窗口|相同；不做长序列|
|结果状态|已完成训练89604、评测89605、汇总89606和独立审核|最新冻结版retry3，作业90244在本次单次检查仍PENDING；没有正式训练/评测结果|

## 版本与来源（不要混淆旧失败记录）

- **RIA**：继承远端分支 `research/ria-20261207` 的提交 `40cd02dc88e851ec86535e701d307fd0e6492d66`，其中已发布完成结果；仓库目录名仍为 `ria_20261207_v1`，实际完成实验服务器根为 `/space/mawb/ria_20261207_retry1`。不要用服务器旧v1目录的89599失败状态覆盖已完成的retry1结论。本分支保留该提交的RIA目录原样。
- **Retokenization**：本次导入 `/space/mawb/object_aware_retokenization_frozen_89557_20261208_retry3` 的完整最新冻结版源码、协议与验证收据，原始文件hash见 [PUBLICATION_MANIFEST.json](../object_aware_retokenization_frozen_89557_20261208_retry3/PUBLICATION_MANIFEST.json)。早期全模型微调被用户取消，不是当前方案；历史重试说明只作来源审计。
- 状态按本次发布检查记录，不做后台监控。无权重、数据、optimizer或运行环境上传；完整实现可阅读，不意味着在网页端可直接运行训练。

## 具体实现与训练入口

|用途|RIA|Retokenization|
|---|---|---|
|核心网络|[ria_identity.py](../ria_20261207_v1/source/streamid/ria_identity.py)|[retokenization.py](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/retokenization.py)|
|加载/冻结/接入|[ria_common.py](../ria_20261207_v1/ria_common.py)、[model.py](../ria_20261207_v1/source/streamid/model.py)|[frozen_common.py](../object_aware_retokenization_frozen_89557_20261208_retry3/frozen_common.py)、[model.py](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/model.py)|
|训练|[train_ria.py](../ria_20261207_v1/train_ria.py)|[train_frozen.py](../object_aware_retokenization_frozen_89557_20261208_retry3/train_frozen.py)、[training.py](../object_aware_retokenization_frozen_89557_20261208_retry3/source/streamid/training.py)|
|评测|[evaluate_ria.py](../ria_20261207_v1/evaluate_ria.py)|[eval_retoken.py](../object_aware_retokenization_frozen_89557_20261208_retry3/eval_retoken.py)|
|协议|[PROTOCOL_ZH.md](../ria_20261207_v1/PROTOCOL_ZH.md)|[PROTOCOL_ZH.md](../object_aware_retokenization_frozen_89557_20261208_retry3/PROTOCOL_ZH.md)|
|结果/验证|[SUMMARY.json](../ria_20261207_v1/evaluation/run/SUMMARY.json)、[RESULT_REVIEW.json](../ria_20261207_v1/validation/RESULT_REVIEW.json)|[冻结验证](../object_aware_retokenization_frozen_89557_20261208_retry3/validation/)、[SUBMISSION.json](../object_aware_retokenization_frozen_89557_20261208_retry3/SUBMISSION.json)|

## 已有证据与讨论边界

RIA完成结果中，B1相对同预算B0c的Existing准确率下降0.343个百分点；B2相对B1增加0.191个百分点，但物理场景聚类区间跨零。B3几何NEW提高判新倾向，Existing与NEW Precision明显退化。显著正面变化主要来自纯语义身份模块继续训练，不能归因于重建信息。全部负面结果和142物理场景聚类审计均保留。

Retokenization的动机来自旧冻结Residual Admission：Error-After减少24.13% Token、Novel PSNR损失0.3365dB，同预算优于其它筛选；但历史单独回渲L1变差，未支持旧OME有效吸收新观测。当前R2/R3仍需正式结果，不能根据“新Anchor覆盖”或新模块有梯度就声称改善质量。

两套模块未来相接时存在反馈：RIA改变预测ID与Membership路由，进而改变Retokenization输入分组和预算；Retokenization改变历史Spatial Token/GS，进而影响下一帧RIA证据。在两Context设定中这种反馈还没有经历多次循环。讨论联合设计时，需要单独考虑关联错误传播、分裂/合并、预算匹配、ID保护及历史回渲，不把各自独立对照直接当联合收益。

## 网页读取方式

GitHub源码浏览器或raw文本可按文件读取。若某个GPT会话不能访问私有仓库或不能展开目录，请把 `CORE_IMPLEMENTATIONS.md` 与此页上传给它，或使用同目录导出的讨论包。链接可读性由该会话的GitHub访问能力决定，不能保证仅粘贴目录链接就会自动读完所有文件。
