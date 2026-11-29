# StreamVGGT + Token Grouping + MOTIP 基线 v1

此目录是独立的新实现，分支 `research/streamvggt-motip-v1-20261129`。不导入 B2/V3/V4 理解网络，不修改其配置、Checkpoint 或任务。

## 来源核对

- [StreamVGGT](https://github.com/wzzheng/StreamVGGT/tree/05682bcb05683c4c71522e9cb618fc8ca349063c)，固定 commit `05682bcb05683c4c71522e9cb618fc8ca349063c`。阅读 aggregator、attention/block、Camera/DPT heads、pose 编解码及公开 forward/inference。[论文](https://arxiv.org/html/2507.11539) 的训练按帧 block-causal，帧内不是逐 patch 自回归。当前实现直接调用原生 aggregator 一次处理全部四帧；流式接口直接调用 aggregator 的持久 KV，不使用每次调用会重置缓存的高层 inference。
- [S2GS 论文 §3.2](https://arxiv.org/html/2603.14232)：训练并行因果注意力，推理缓存历史、直接累积 GS。项目页链接到 [stdcoutzrh/S2GS](https://github.com/stdcoutzrh/S2GS)，检查时为空仓库，无法声称复用其网络代码。本实现只借鉴该机制，不引入其蒸馏、对比或语义 Backbone。
- [InsTok3D](https://github.com/yoomimi/instok3d/tree/d790488235f7d9ee8688c4640e7fb14fae786823)，固定 commit `d790488235f7d9ee8688c4640e7fb14fae786823`；阅读 anchor_recon/model、encoder、assignment、renderer 与 recon_seg loss。[论文 §3.1–3.2](https://arxiv.org/html/2606.29513) 简写为对象间 Softmax，官方实际代码还包含零 logit 的 VOID 通道、投影后余弦相似度及学习温度；渲染时把剩余透射率归入 VOID。本实现采用这些明确的背景处理，不复现其特征蒸馏。
- [MOTIP](https://github.com/MCG-NJU/MOTIP/tree/ffc0e905ac196a603027eca8d18fb0dff48c8bcc)，固定 commit `ffc0e905ac196a603027eca8d18fb0dff48c8bcc`。[论文](https://arxiv.org/html/2403.16848)，阅读 IDDecoder、TrajectoryModeling、IDCriterion、runtime_tracker、train.prepare_for_motip，以及 data/transforms 中的 GenerateIDLabels / TurnIntoTrajectoryAndUnknown。`vendor/motip` 实际迁移官方 IDDecoder、FFN 与 TrajectoryModeling，保留 ID one-hot 到 embedding 的线性字典、feature/ID 拼接、多层 cross/self attention、NEW 查询词、相对时间偏置和词预测。官方数据端 randperm 及严格历史 cumulative born-mask 对应本实现的随机映射/NEW target；首版不启用其人工轨迹遮挡/错配增强。不使用普通 ID 分类器替代。
- 现有重建：`experiments/stage_a_20261123_v1/A2/model_code` 的 native QuerySplat/anchor_geometry/numeric_head、RGB+ray 条件颜色分支及 SH1/gsplat renderer；旧流式 `streaming_v1/data.py` 的 4 Context + 4 disjoint Target、场景级 panoptic 标签及 metrics。来源路径和抽取变更见 `LOCAL_REUSE.json`、`SOURCE_MANIFEST.json`。

## 张量与计算流程

`RGB[B,4,3,256,256] → Frozen StreamVGGT[518, patch14] → 4 taps[B,4,1369,2048] + world Pointmaps + Depth + Camera → per-frame anchors → native QuerySplat reconstruction blocks → 1024 reconstruction tokens/frame → 16 children/token → Object Decoder(100 learned shared initial queries/frame) → class21, token association101, MOTIP identity257`。

重建与 Object Decoder 将 B×T 合为独立 batch；所有交互均限定当前帧 Reconstruction Tokens。重建包含 12 个原生 DecoderBlocks 和 6 个原生颜色 DecoderBlocks，保留当前帧 RGB/Plücker 条件。每帧只解码一次。历史只保存 emitted tokens/GS 和对象记录；GS 几何、外观均不重新预测、不筛选、不淘汰、不更新。4 帧合计 4096 tokens / 65536 GS。

几何初始化抽取现有 `seed_anchors` 的置信度网格覆盖 + FPS + kNN 半径。Feature Adapter 保留四层归一化/混合/投影思路，适配 37×37 网格；不再硬编码 2 views/32×32。重建参数重新初始化，不加载旧理解或任务 Checkpoint。当前代码保留重建机制和原生 attention block，不声称旧重建网络逐参数/逐输出等价：去除了旧离线输入约束和 eye/special-token 路由，混合器与输出头按新输入接口建立。几何输出保留官方共同 gauge；content normalization 不改变输出 XYZ。

Object Decoder 为 cross attention、可选同帧 self attention、FFN/LN。100 个 learnable queries 每帧重新使用初值，不能把 Query Index 当全局 ID。分类为 ScanNet20+No-object；token 的 Query/VOID 归属按 child 顺序 `repeat_interleave(16)`。No-object 的质量退回 VOID，禁止重归一化剩余 queries 强占区域。

## 两种因果性

StreamVGGT global attention 允许 `key_time <= query_time`；MOTIP cross attention 禁止 `key_time >= query_time`。Object/重建/颜色均不跨时间查询额外 tokens。MOTIP 同帧 unknown self attention 不携带 GT ID，允许同帧对象交互；历史记录经过的 FFN 不混合时间，因此并行构造所有记录不会传播未来标签。

第一帧和任何空历史前缀跳过 ID cross attention，直接 NEW。训练 Hungarian 后仅 matched Things 参加 ID Loss；每 clip 随机原始实例→dictionary word 映射，Teacher Forcing 历史身份，目标为严格历史词或 NEW。Stuff、未匹配、Ignore 不进入 ID Loss。ID CE 沿用官方剔除首帧/无效对象及按有效对象归一化；当前单场景实现不额外用 focal/auxiliary losses。

推理只用 predicted Class/Mask/ID 记录，完全没有 GT ID 参数。历史对象存 raw feature、word、时间、类别分布、置信度、有效 mask；word 对应的 embedding 由官方 dictionary 在解码时生成。padding 记录不参与注意力。Hungarian 在历史词和重复 NEW 列间分配，禁止同帧重复历史 ID；NEW 分配从未使用的词，暂离物体不释放身份。容量耗尽显式报错中止场景，不循环复用。

## 官方限制与适配

1. StreamVGGT 高层 `forward` 的 cache 参数未传入 aggregator；高层 `inference` 会重新初始化缓存。适配器直接调用原生 aggregator 和 heads，并显式持有全部缓存。
2. 官方 aggregator cached special-token slicing 只适合 batch=1；推理强制 B=T=1，训练可沿 B×T 并行。
3. 官方 Camera Head 多轮 refinement 共用一套缓存，导致同帧不同 refinement 被追加。`camera_cached` 使用 `[refinement][trunk_block]` 独立 KV；权重和每轮运算不变。小尺寸官方 Camera Head 的并行/流式测试验证修复，完整预训练模型结果必须看 GPU 收据。
4. MOTIP 官方相对时间查询建立 O(L²) lookup，并受 rel_pe_length 限制；移植版直接计算相对 age，支持范围内输出与官方相同，超过 4095 的年龄饱和至最后一个 embedding，历史记录仍保留。保留官方 learnable temporal bias，不新增 3D 位置编码。
5. MOTIP 视频 tracker 会回收词并裁剪轨迹；静态场景版本取消回收/裁剪，只保留其 assignment 思路。官方 `shuffle()` 引用了当前类中不存在的属性，本基线不调用它，而在 clip 数据标签端随机映射。
6. Pointmap 是 common world/first-reference 表示，depth 是相机 z，pose 解码得到 OpenCV world-to-camera `[R|t]`。官方 pose quaternion 为 **XYZW / scalar-last**，直接使用其 pose codec；Gaussian quaternion 为 gsplat 的 **WXYZ / scalar-first**，两者不能混用。使用统一逆矩阵为 c2w，render 时才转换为旧 renderer 的转置 w2c。
7. StreamVGGT 不是旧 metric-Omega，禁止直接沿用每帧 `.15` 或中位深度归一化。Novel render-only camera conversion 用已观察 Context poses 拟合共享尺度、第一相机旋转及平移，不修改 tokens/GS，不用 Target RGB/depth。尺度策略是明确的协议适配，不能与旧固定 metric gauge 宣称逐项等价。单帧/无平移情况下相机 pose 本身无法定尺度，代码报错；不能伪造 1-frame metric Novel 指标。完整长序列协议仍需验证。

## 渲染、监督与评测

Gaussian feature channels 为 `[ID slots, wall, floor, void]`。同一 word 的跨帧概率贡献相加，不混合整数 ID。语义由置信度加权的类别概率和确定性归一化得到，离散全景类别始终使用获胜全局 ID 的统一类别，GS 几何/外观不变。实例渲染保留 alpha，剩余透射率归 VOID；低 alpha 不能通过除 alpha 变为肯定的前景。

训练每帧匹配 cost 为 2×class + 5×BCE + 5×Dice；CE 的 no-object 权重 .1。总损失为 RGB L1 + .2×SSIM loss + .05×LPIPS + .01×既有 opacity regularizer，加 .2×class、.5×(local BCE+Dice+Novel teacher-forced BCE+Dice)、.1×ID CE。各权重在 Config 中配置。没有 contrastive、几何蒸馏、3D matching、admission 或 token update loss。

训练 Novel mask 标注 `teacher_forced`，只监督已被观察前缀覆盖的实例，未观察到的 GT Thing 像素忽略。真正评测重新 reset 并逐帧运行预测身份。主 Context/Novel mIoU/PQ/AP50 使用 predicted masks+predicted IDs；Oracle 诊断只替换 GT-matched identity，固定预测 masks、类别、可见性过滤和几何，不把 GT 类别替换进去。AP 使用旧流式接口的 class-aware 101-point AP；PQ 和实例掩码按当前 scope 的所有 view 拼成同一 scene mask。

ID Switch 要求 Hungarian 匹配、有效 Thing、预测二值 mask 与对应 GT IoU>=.5，再比较相同场景 GT 实例连续有效匹配的 predicted global ID。Query Index 改变不算 switch。未实际观测的指标写 None/不输出 TensorBoard scalar，禁止零值冒充。

## 验证和发布门槛

CPU 测试只证明小尺寸官方模块/结构性质，不能证明真实重建质量、GPU 内存或 pretrained 数值等价。GPU preflight 按顺序执行完整 checkpoint 严格加载、改第四帧的端到端检查、相同身份上下文下 ID 因果/并行检查、四帧并行与四次 cache 比较、真实 RGB 的 1/2/4/8/16 帧 cache/累积工程检查、真实 ScanNet Forward/Backward/AdamW、固定 2 场景 256 updates、自由运行与 Oracle 指标和可视化。任一正确性失败即停止，不进入 overfit。

preflight 的 overfit gate 要求 reconstruction/classification/BCE/Dice/ID 五项均下降，Context predicted-ID PQ/AP50 均>.1，local matched mask Dice>.5；这只是可审查的门槛，还必须检查身份和图像。GPU 验证/overfit 未完成前不提交正式训练。正式 4 epochs、global batch8、warmup5% 和 Cosine LR 应在通过后按稳定配置接入；当前不声称正式训练器、多卡恢复或长序列指标已完成。

执行 `python -m pytest streamid/tests -q` 运行 CPU 测试；`python -m streamid.gpu_preflight --root EXP_ROOT --run ATTEMPT_ROOT` 是独立验证入口。TensorBoard、checkpoint、逐项收据均位于新的 ATTEMPT_ROOT。按照 `/space/mawb/AGENTS.md`，提交后只核对一次 Slurm 接收状态并停止轮询；需要后续通知检查结果。

## 并行 / Cache 一致性修复更新

默认 Anchor 初始化现为固定图像网格的因果 Pointmap 采样（1024 时为 32×32），避免置信度 argmax 和 FPS 集合/排名在微小舍入下跳变。仍使用场景共同坐标、原几何支持半径、原 Anchor Query 重建/颜色 Decoder，每 Token 16 GS。旧 FPS 可配置保留；其选择集合的数值不连续性不能只靠排序消除。Frozen StreamVGGT 统一 FP32 MATH SDPA。原因、失败证据、数值验收和采样质量待验证项以 CONSISTENCY_FIX_ZH.md 为准；未增加对象/身份模块。
