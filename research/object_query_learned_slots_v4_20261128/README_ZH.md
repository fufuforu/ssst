# Learned Slots V4（2026-11-28）

独立版本：`/space/mawb/object_query_learned_slots_v4_20261128`。不改动B2、V3及已提交的作业。

## 核心路径

首帧以可学习的 `Q0 ∈ R^(100×256)` 初始化对象槽位。后续使用上一帧更新后的Q，绝不每帧重置。当前候选Spatial Tokens与经过原循环模块更新的历史Spatial Tokens提供3D位置、latent及Semantic Token证据，统一Object Decoder通过Self-Attention和Cross-Attention更新100个Query。没有对象Proposal、Affinity、推理Hungarian、对象GRU或新增Query的硬Birth接纳；100槽始终存在，Query ID等于固定槽编号。

对象分类为原18类Thing加no-object。预测的单类foreground最高概率用于记录模型侧占用程度，不使用GT判定。尚未占用槽持续更新以发现新对象；已占用槽使用预测visibility和预测视锥门控，出视野时保留Query及几何中心，不删除或重置。GT绑定仅存在criterion中，与模型侧占用是两件事。

对每个更新后的Token，投影成key，与100个Query和2个Stuff向量产生logits，沿这102个通道softmax：

`p[n,q] = softmax_q(token_key[n] · query_mask[q] / sqrt(D))`

`membership[n*16+j,q] = p[n,q], j=0..15`

16个子GS共享同一父Token分配，原GS几何/颜色输出不变。使用原渲染器将概率作为feature渲染实例mask，Query类别概率组合得到语义与全景结果。因此子GS不能在一个父Token内部划分不同实例，这是本实验显式引入的表达约束。

100槽上限不等于自动解决身份漂移：训练使用场景一致GT Instance ID，既有绑定保持、不可见不解绑；只把未绑定槽与当前尚未被绑定的GT做Hungarian。即使所有Query仍预测no-object，也照常获得类别与渲染mask监督。GT不会写入State、重置Query或改变实际前向。没有新Query接纳失败导致发现监督缺失的问题。100个槽均已绑定时记录未表征GT容量溢出，不覆盖旧绑定。

## 保持的部分

1024 Spatial Token/帧×16GS、四帧完整BPTT、100对象槽、原数据manifest和训练预算。Spatial Token仍使用原超点/SAM/预测几何初始化；本次替换的是Object Query初始化，未删除Spatial超点。原冻结Omega/SAM、12层重建及6层颜色Decoder、相机/深度、空间更新和渲染支撑源码不变。

`detach_anchor_for_understanding=true`沿用理解/几何任务隔离：Query读取更新的几何latent，但理解损失不回传其几何分支；Semantic Tokens、Learned Queries、分类和token-key分配头正常反向。该开关显式存在且双向行为有测试；本次不额外混入解除隔离的实验组。

Object-guided Spatial Admission继续使用同一100槽关联。已占用历史槽对应的可靠GS在同对象内检查冗余；新占用、Stuff和不确定归属沿用原策略。Spatial Token接纳继续独立，固定Query数量不随其接纳而减少。

## 代码及验证

- b2/objects.py：learned初值、持续更新、Token softmax及子GS广播。
- b2/model.py：流式接入和同槽位的GS关联。
- b2/supervision.py：固定GT身份、free-slot/newborn-only训练匹配。
- b2/losses.py、memory_losses.py：保留重建项，为full和solo使用一致的槽位监督；匹配cost包含所有有效像素上的负证据。
- b2/preflight.py：两个原manifest真实场景，完整前后向、两次AdamW、末帧到首帧及learned初值梯度、16子GS概率一致、概率归一化、无GT推理、状态恢复、全景指标及TensorBoard事件验证。

原重建与全景指标保留，新增绑定/空闲槽数量、槽位占用、发现/重复占用、身份一致性、Query更新幅度等。旧配置中的Proposal/Birth/detection权重仅作父配置溯源，不用于本版本的对象接纳或损失。

CPU结果见CPU_TESTS.log；GPU是否通过以preflight/COMPLETE.json为准。提交或RUNNING不等于通过。不设置PSNR/发现率等短训质量门槛，不自动提交正式训练。

按用户最新指令，preflight改为单卡3090/4090，保持完整AdamW和相同模型配置；用于检查目标24GB硬件是否可运行，不据此直接推断多卡显存。未宣称新版本更省显存或效果更好。TensorBoard接入原V3的6009服务，以learned_slots_v4子目录独立展示，B2的6008不变。
