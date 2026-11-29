# 并行 / KV Cache 一致性修复

历史失败：作业 88433（RTX 4090）中，未来帧扰动的因果检查通过，ID Decoder 在相同历史身份上下文下的并行/逐帧检查通过，但重建 Token 差异最大 2.026817、GS 1.476757。历史源代码和失败结果保存在 validation_v1，不覆盖。

## 定位证据

作业 88452 对相同官方预训练模型做逐层数值跟踪及两组控制重放：

- DINO patch convolution 输出完全相同；DINO 第一个 Transformer block 开始出现形状相关的 FP32 舍入差异。最后层原始特征的相对 L2 误差约 1.2e-6。不能据此判定 Cache 读取了错误历史。
- 原采样器在默认注意力后端下，四帧有 48/4096 个 FPS 序号对应不同源像素，三帧采样集合完全相同，一帧仅一个采样点不同；MATH 后端四帧采样集合完全相同，但 FPS 排名仍变化。
- 给定完全相同的几何输入，下游 B*T 并行与逐帧计算通过原 atol=rtol=1e-4 检查。
- 固定完全相同的 Anchor 计划，再输入真实 Cache 特征，Token 最大误差 8.54e-5、GS 7.03e-5、Mask Logit 3.96e-5，均通过原检查。
- 旧代码把 FPS 贪心序号直接绑定可学习 slot / color_slot；少量近似等距点的选取次序交换，因而造成按 Token 索引比较时的大幅不一致。

原始 JSON、逐层跟踪和几何输入保存在 consistency_diagnosis_v1/run/{default,math}。候选池也存在极小置信度差引起的离散选择变化；本修复不能承诺任意输入、任意硬件上的 FPS 集合按位相同，必须保留跨场景 GPU 复验。

## 修复与验证标准

1. 保留置信度分网格候选和三维 FPS，不改变采样数量、模型结构或参数量。选完 FPS 集合后，按源像素位置规范排序，再绑定 Query slot；不会使用历史/未来帧决定排序。
2. FrozenStreamVGGT 并行及 Cache 路径统一使用 PyTorch FP32 MATH SDPA，避免自动派发对不同形状选用不同注意力内核。原有官方因果 Mask 与 KV Cache 保持使用。该后端会影响时延及峰值显存，需要单独测量；不代表可在任意长度下运行。
3. Anchor 源像素编号必须完全相同。Token、GS、Object Token、Class、Mask、几何输出仍用原 atol=rtol=1e-4；不会用宽容差掩盖离散变化。
4. 冻结特征原始误差、raw allclose 状态完整记录。该特征进入 Adapter 前逐层经过 LayerNorm，因此验收同时要求此实际归一化接口通过原 allclose 标准，原始特征相对 L2 <= 1e-5。原始特征不承诺逐元素通过统一绝对容差，报告中必须明确区别。
5. 新增 FPS 排名扰动见证、精确源像素验收、特征接口与原始漂移双重门槛的 CPU 测试。verify_consistency 对两个训练场景和两个验证场景做因果性及并行/Cache 检查，包含最初失败 Clip。ID 检查继续固定历史身份，严格区分 Teacher Forcing 和自由运行。

GPU 修复验证尚需读取独立作业的 COMPLETE/FAILED 与逐字段检查结果；本文件不作为已通过证明。此修复作业不执行反向、优化器、Overfit 或正式训练。
