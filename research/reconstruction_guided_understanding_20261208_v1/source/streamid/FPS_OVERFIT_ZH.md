# 恢复 FPS 与四帧小场景学习验证

按用户要求恢复 FPS，避免为数值比较通过而改变已验证的重建采样机制。先前 image_grid 结果及 88457 收据仅证明该配置，不转用于当前 FPS 配置。

## 恢复范围

Config.anchor_sampling 默认 fps，恢复置信度 20% 分位过滤、48×48 网格候选和原始三维贪心 FPS，保留原 FPS 顺序及对应 slot / color_slot 绑定；不做像素排序。fps_sorted 与 image_grid 仅作为显式可选配置保留，不启动额外消融实验。原重建、颜色、对象、MOTIP、Loss 和学习率不变。

参考源为 LOCAL_REUSE.json 中 dual_stream_initialization.py 的 seed_anchors，测试 fixture 提取其原始函数，包含源顺序的四项返回张量均要求零容差一致。此处恢复的是该成熟函数及本分支原始 Query 绑定，不声称装入了 A2 的训练 Checkpoint 或复现整个 A2 网络。29 项 CPU 测试通过；不等于真实 CUDA 训练成功。

## FPS 一致性验收

- 改变第四帧后的前三帧输出仍作严格检查；原始所有字段的并行/逐帧差异继续保存 PARALLEL_STREAMING.json，允许其 passed=false，绝不改写成严格一致。
- Backbone 因果和数值检查继续保留；MOTIP 在相同历史身份上下文下独立比较，不把 GT Teacher Forcing 与自由运行混用。
- Anchor 以三维 Hungarian 对应记录匹配后的空间误差、Token 相对误差及原来源顺序是否相同。空间 RMS 误差/场景尺度 <=0.001，至少 99% 对应点在 1% 场景尺度内。匹配只用于诊断，不更新或合并 Tokens/GS，也不使用 GT。
- 对实际两套 GS 采用相同观测 Camera，逐帧比较 RGB、Depth、Alpha、对象软 Mask；另渲染每个时间步直接累积的 GS。对象 Mask 同时检查原始 Query 顺序与特征 Hungarian 对齐后的通道，防止通道置换掩盖变化。
- 预先设定门槛：两套预测 RGB PSNR >=50dB，Alpha/Mask MAE <=0.001，前景 Mask 相对 L1 <=0.02，可见处 Depth AbsRel <=0.001。要求渲染有限、有实际 Alpha 和可见深度，拒绝空场景导致的假通过。
- 这些检查只支持有界场景近似一致，不声称 FPS 集合或逐 Token 严格等价。空间对应后的 Token 差异仍可能较大，必须保留。局部 Mask 不是跨帧全局 ID 通道，不将其直接拼接为全局身份；累积几何比较使用 VOID-only 通道。
- 初始化和 256 次更新后都检查；训练后检查失败时保留已生成 Checkpoint/评测/失败收据，不宣称基线验证成功。

## 本次小场景计划

单 A6000 48GB，原网络与参数量，不缩减 1024 Tokens/帧、16 GS/Token、100 Object Queries、256 IDs+NEW。两不同物理 ScanNet 训练场景，固定四帧 Context + 四个不相交 Novel 目标；不输入 Target RGB 到 Backbone。

先通过初始因果/渲染门槛，再执行真实 Forward、Backward、AdamW；首步检查重建/对象/ID 三类非零任务梯度及实际参数变化，记录各模块前向与整步显存/耗时。通过后才继续共 256 次更新，记录 TensorBoard 和 JSONL，在 1/32/128/256 更新评测 predicted-ID 主结果、Oracle-ID 诊断与图像。64 次更新及最后一步保存训练状态。

四帧学习验证优先，本作业显式跳过 1/2/4/8/16 长序列资源测试并记录 NOT_RUN；后续仍需补齐。最终 Overfit 判断必须看各 Loss、Mask 定量与可视化、预测身份关联，不能只靠 Loss 下降。无自动正式训练任务。

训练采用原 AdamW lr=1e-4、betas=(0.9,0.95)、weight_decay=0.05、clip_grad=1、BF16 任务分支 autocast、FP32 冻结 Backbone/MATH SDPA。48GB 是否足够仍由真实首步收据证明；24GB 前向结果不代表训练适配。

按照 AGENTS.md，本次提交后一次有界状态核对即停止；先前持续检查授权已用于并完成上一次修复，不自动延伸到此次 Overfit。
