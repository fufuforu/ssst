# 持久化物体状态更新：源码核查与快速验证协议

## 代码核查结论

检查对象是 89557 step 4172 冻结重建基线、B0c Explicit ID 和 2026-12-08 UGO 快照，源码副本位于本项目 `source/streamid`。

- `Objects.forward` 每帧用当前图像特征、预测几何与 Superpoint cloud 重新初始化 Query，再独立执行 cross/self attention、分类和 Anchor Membership 预测。SAM/Superpoint Query 是理解分支输入，不是持久状态。
- `ObjectMemory` 跨帧保留每个已接受 Query 的特征、分配 ID、时间戳、类别概率与置信度。Explicit ID 将当前 Query 特征与历史 Query 原型比较，结合 NEW gate 和冲突处理分配现有/新 ID。它用于后置身份关联，不负责初始化当前 Object Query。
- `scene_records` 保存历史 Spatial Token、Color Token、Anchor、Gaussian 属性/中心/质量和全局 Membership channel；两类历史都由 `reset()` 按场景清除。
- OME 按当前预测 ID channel 将当前 Token 路由到同 ID 历史 Token。命中时双向更新当前与历史空间/颜色 Token，并仅对发生变化的 Token 重新解码 Gaussian 元数据。历史 Membership channel 不重新预测，也不随 Token 更新而改变；因此它是继承的身份标签，几何/特征改变后可能变陈旧。
- U1/U2/U3 的历史理解模块在当前 Query Decoder 之后读取历史 Token；U2 可用历史渲染 Mask 调整当前 Membership，U3 可按可见历史区域生成候选。它们没有把持久化 Object Query 作为当前 Decoder 的输入。
- U2/U3 会用预测相机把完整历史 Gaussian 场景回渲到当前视角，得到 RGB、depth、alpha 和 Membership Mask；再用预测深度、RGB 重投影误差、Backbone confidence 形成软可靠性。此路径已存在，但仅用于当前 Query 后处理/补 Query，没有更新持久物体状态。
- 正式评测 `evaluation/evaluate.py` 先按预测相机处理当前两帧，再用公开的目标 RGB 预测 Novel camera；正式评测不使用 GT 相机。GT 语义/实例仅用于事后分数。新的学习和自由推理沿用这一因果约束。

## 递进实验

| 组别 | Query 状态 | 三维投影引导 | Membership 更新 | 可训练新增模块 |
|---|---|---|---|---|
| P0 | 每帧重建 | 无 | 每帧预测 | 无，严格 U0/Explicit ID 基线 |
| P1 | 持久 Query + 当前观测更新 | 无 | 当前帧预测 | 固定 `PersistentStateUpdater` |
| P2 | P1 | Gaussian 回渲 Mask/深度/alpha/confidence 软支持 | 当前帧预测 | 与 P1 完全同构、同参数量 |
| P3 | P2 | 同 P2 | 对可靠历史 Membership 做限幅软继承，可被当前预测修正 | 与 P1/P2 完全同构 |

每帧先得到当前 Superpoint Query，再用 Explicit ID 的语义特征相似度和 P2/P3 投影重叠执行一对一匹配。匹配成功的旧物体 Query 放入 Decoder 的持久查询槽，保留对应全局 ID；未匹配 Superpoint 仍作为当前发现/新物体候选。持久 Query 从当前 Decoder memory 读取新观测后由 updater 门控更新。未匹配状态不更新，避免不可见物体被无意义改写。可靠性只作为软先验；不能以历史覆盖为由直接删掉当前候选。

P1/P2/P3 使用同一个更新网络：持久 Query、当前解码结果和当前空间支持分别映射到 256 维，拼接预测匹配置信度/投影可靠性后得到更新门控和 residual。P1 的空间支持与投影可靠性置零；P2 启用重建引导；P3 额外用渲染的旧 Membership 调整当前 Anchor Membership，最多混入 50%，保留至少一半当前预测用于纠错。

## 公平性与因果控制

- 从 89557 step 4172 + B0c 初始化；冻结重建主干、Renderer、分类头、Explicit ID 和原有 Object Decoder，只训练新增 updater。P1/P2/P3 新增参数量与优化器步数相同。
- P0 使用同一窗口、初始化和不训练预算。训练窗口、Stage A 48 窗验证窗口、12 个 holdout 继续沿用既定 `PLAN.json`，按物理场景隔离。48 窗口为目的性诊断集合，只能筛机制，不能作为泛化结论。
- 第一阶段各方案先做 3-step GPU 门禁，再做 step 0/100/300/500 曲线；每个检查点都验证冻结权重哈希和 checkpoint 读回。短训无收益时不自动扩成正式训练。
- 必做因果对照：P2 在同参数/同预算下，将历史物体与投影 Mask 对应随机置换；P3 另跑 membership-shuffled 或关闭继承消融。若随机历史仍给出相近收益，不归因于有效空间记忆。
- 使用自由预测 ID 评测。GT 只用于原有语义/Mask 监督和事后指标；任何 Oracle 对齐单独标记，不进入正式结果。
- 多帧评测以同一物理场景中按时间排序、相邻目标帧去重后的 RGB 序列逐帧调用 `model.step`；报告状态数、ID 切换、重复/NEW、最近观测时间、Membership 漂移和遮挡后恢复。短窗口指标与多帧累积指标分开汇报。

## 主要指标

复用 mIoU、T-mIoU、T-SR、PSNR/SSIM/LPIPS；另按预测 ID 统计 ID 保持率/切换、NEW precision/recall、重复 query、ID 冲突、保留未见状态的数量、重投影支持置信度、membership 继承/修正比例、GT 事后 Membership IoU，以及旧可见区域前后 Mask 漂移。GT 指标不参与路由。

## 现阶段边界

当前代码是可运行的最小验证原型，不等于已证明有效的方法。核心假设是 decoder 输出的持久 Query 能在跨帧动态 Superpoint 变化时保持稳定；P1/P2 的差异必须在同预算和打乱对应对照下评估。三维回渲本身也可能受相机/几何误差影响，所以投影使用软可靠性，不作为硬匹配约束。旧 Membership 经 OME 特征/几何更新后可能陈旧，是 P3 要检验的对象，不应假设可无条件继承。

## 方法学记录

实验协议中的证据单位、混淆控制、因果边界和“门禁不等于效果”的区分遵循 Scientific Agent Skills 的批判性实验设计流程：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065

## 运行入口

- `persistent_gpu_gate.py --variant P1|P2|P3`：单卡 3-step 梯度/冻结/自由 RGB/checkpoint 门禁。
- `persistent_train.py --variant P1|P2|P3`：短训，step 100/300/500 保存轻量 updater checkpoint 和阶段评测。
- `persistent_evaluate.py --variant P0|P1|P2|P3`：固定 48 窗自由推理；可选因果打乱历史对照。
- `tests/test_persistent_state.py`：一对一匹配、隐藏状态保持、可修正 Membership、Updater 梯度单元测试。
