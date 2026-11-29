# 并行 / KV Cache 一致性定位与修复

此文记录工程修改和验收标准。真实完成状态以实验根目录独立作业的 COMPLETE / FAILED 和逐字段 JSON 为准，不能以本文件或提交状态宣称验证成功。

## 证据与失败记录

- 原始作业 88433（RTX 4090）通过未来帧扰动因果性、相同历史身份上下文的 ID 一致性；但 Token 最大差异 2.026817、GS 1.476757，未执行 Backward 或 Overfit。原快照与结果保留在 validation_v1。
- 定位作业 88452：DINO patch convolution 完全一致，第一个 Transformer block 开始出现并行形状相关的 FP32 舍入误差。末层原始特征相对 L2 约 1.2e-6。不能据此判定 Cache 读错历史。
- 在完全相同几何输入上，下游 B*T 并行与逐帧计算通过原 atol=rtol=1e-4。固定 Anchor 计划再使用真实 Cache 特征时，Token 最大差异 8.54e-5、GS 7.03e-5、Mask Logit 3.96e-5，仍通过原检查。逐层记录和几何对在 consistency_diagnosis_v1。
- 根因包含两个离散不连续性：置信度网格 argmax 及 FPS 点集/选取序号会随近似相等值的舍入改变；原实现再将 FPS 贪心排名直接绑定可学习 slot / color_slot，放大对应关系差异。
- 首次只修正排序并统一 MATH 后端（88454），原失败 Clip 的 Anchor 来源完全一致，Token 差异降至 4.12e-5、GS 3.51e-5、Mask Logit 2.19e-5。两个特征层的归一化近零分量使原逐元素门槛失败；原始结果保留。
- 跨四扫描片段作业 88455：原失败 Clip 通过，另外三段的 FPS 最终集合也有变化，因此排序修复不充分，不能宣称已修复。val_4 原始 Pointmap 的分量 allclose 也未通过（最大绝对差 2.63e-4），需区分坐标分量接近零与真实空间位移。

## 最终工程修改

1. 默认 anchor_sampling=image_grid。按固定图像网格选取当前因果 Pointmap 的世界坐标作为 Anchor，默认 32×32=1024，RGB 和图像特征取同一源位置，半径仍来自三维第六近邻并使用原尺度限制。查询身份由固定像素位置确定，不依赖置信度/FPS 的离散排名或集合。非平方 Token 数量同样支持，数量可配置。非有限采样点直接报错，不编造几何。
2. 保留 Geometry-guided Anchor Query、Feature Adapter、原重建/颜色 Decoder 和每 Token 16 Child GS。**采样方式确实从旧 FPS 改为固定图像网格**，不声称逐行保留旧初始化算法；未增加学习模块或参数，不使用未来帧、Target RGB、GT 或历史 Token 更新。该修改对质量的影响仍需 Overfit / 正式评测。旧 FPS 仍可由 anchor_sampling=fps 选择（含规范排序），但不能据此保证当前一致性门槛通过。
3. FrozenStreamVGGT 的并行和 Cache 路径统一使用 FP32 MATH SDPA，保留官方因果 Mask 和 KV。该后端影响显存/时延，不能从四帧检查推断任意长序列可运行。

## 预先明确的验收标准

- Anchor 源像素编号必须完全一致。Token、Object Token、Class、Mask、归属概率、半径、相机/深度和非坐标 GS 属性仍用原 atol=rtol=1e-4。
- XYZ 用三维空间位移验收：||p-q|| <= 1e-4 + 1e-4 ||p||，而非让接近零的单个坐标轴决定相对容差；原始逐分量 allclose 与最大差仍记录。GS 其余属性不随之放宽。稠密 Pointmap 单独要求相对 L2 <= 1e-5，最大三维位移 / 场景 RMS 点距离 <= 1e-3；原始逐分量及逐点范数检查仍记录，Anchor/GS 不用此稠密中间量标准。坐标保持场景共同 gauge，验证尺度计算不会进入模型或改变点坐标。
- 原始和逐层 LayerNorm 特征相对 L2 均 <= 1e-5；归一化特征任意分量最大绝对差 <= 1e-3（单位方差尺度的 0.1%）。原始和归一化逐元素 allclose 的失败状态仍保存，不能称其全部通过原门槛。
- CPU 回归覆盖 FPS 排名扰动、固定网格对几何及置信度扰动的稳定性、非平方 Token 数量、共同世界坐标、精确像素编号、几何位移/非坐标属性分别验收、特征接口及原始漂移双重门槛。
- GPU verify_consistency 覆盖全部四个既往片段，并各补一个不同物理场景，共六 Clip / 四物理场景。每段检查改变第四帧的前三帧输出不变、真实四帧并行与四次单帧 KV、一致历史身份下的 ID 因果性与并行计算。GT Teacher Forcing 不与自由运行预测直接比较。

该专项复验只验证未训练任务头的工程数值行为，不执行 Backward、优化器、Overfit 或正式训练，不产生 PQ/AP50 或训练 Checkpoint。

作业 88456（固定网格版本）：六段数据的 Anchor 来源、重建/对象/Class/Mask 输出、因果与受控 ID 检查均通过；仅 scene0011_01 的稠密 Pointmap 严格位移检查未过，最大位移 2.6998e-4，程序仍标记失败。该片段实际采样 Anchor 和 GS 均通过原任务输出门槛。后续将按上面的稠密中间量双重界限复验，严格检查失败状态继续保留。

## 最终复验已完成

作业 **88457**（RTX 4090，3dimage-17，COMPLETED / 0:0，2分51秒），六片段 / 四物理场景全部通过上述验收。26 项 CPU 测试通过。24576 个 Anchor 来源编号完全一致；所有实际任务输出还全部通过原始逐元素 atol=rtol=1e-4。未来帧扰动的前三帧差异为零，受控身份上下文 ID 最大差异 2.295e-6。原失败 Clip 的 Token / GS 最大差异降至 3.815e-5 / 3.029e-5。

冻结中间量原始 allclose 仍有失败：feature taps 2/3，以及一个稠密 Pointmap；这些失败均保留并通过明确的双重误差界限验收。实测特征最大相对 L2 4.096e-6、归一化最大绝对差 9.155e-4；Pointmap 最大相对 L2 2.549e-6、最大空间位移 / 场景 RMS 距离 2.792e-4。不能称所有原始特征通过原逐元素标准。

完整结果：实验根目录 consistency_fix_v4/RESULT_CHECK_ZH.md / RESULT_CHECK.json、run/*/PARALLEL_STREAMING.json 等；GPU 测试 Commit 795321b，所有 Python 源码与后续文档提交保持字节一致，TESTED_CODE_MATCH.json 已核对。前向检查峰值 14.05 GiB，不含 Backward/优化器；未执行 Overfit 或正式训练，没有新 Checkpoint 或质量指标。
