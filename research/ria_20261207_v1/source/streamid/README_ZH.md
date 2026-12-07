最新训练首步状态：88458 的两场景 FPS/渲染初始检查通过，但首步 ID BF16/FP32 scatter 报错，更新0次、无 Checkpoint。已做最小 dtype 修复并通过33项CPU测试；新 GPU 复验以 fps_overfit_v2 收据为准。说明见 [AMP_SCATTER_FIX_ZH.md](AMP_SCATTER_FIX_ZH.md)。

# 当前更新：恢复 FPS 并验证学习

默认已恢复 A2 来源的原始 FPS 顺序及 Query 绑定，当前分支 research/streamvggt-motip-fps-overfit-20261129。固定网格仅可选保留。最新计划与数值验收见 [FPS_OVERFIT_ZH.md](FPS_OVERFIT_ZH.md)。先前固定网格 88457 的通过记录是历史配置结果，不代表当前 FPS 已完成 GPU 或 Overfit 验证。当前 29 项 CPU 测试通过，实际进度以实验根目录最新 STATUS/HANDOFF 和 fps_overfit_v1 收据为准。

---

# 独立 StreamVGGT–MOTIP 基线

完整架构、来源和已知接口差异见 [ARCHITECTURE_ZH.md](ARCHITECTURE_ZH.md)。并行/Cache 故障定位、采样方式修改和数值验收标准见 [CONSISTENCY_FIX_ZH.md](CONSISTENCY_FIX_ZH.md)。默认初始化现为固定图像网格的因果 Pointmap 采样，保留几何 Anchor Query 重建；旧 FPS 可配置但存在离散跳变。此版本目前处于**预训练权重接入及 GPU 正确性 / Overfit 验证阶段**，不是已完成正式训练的结果。

实验根目录：`/space/mawb/streamvggt_motip_v1_20261129`。

| 交付项 | 实际状态 / 位置 |
|---|---|
| 分支 | `research/streamvggt-motip-consistency-fix-20261129`，独立 sparse worktree `code/` |
| Commit | 以实验根目录 `GIT.json` 为准，避免文档自引用 commit |
| 架构 / 官方差异 | 本目录 `ARCHITECTURE_ZH.md`、`vendor/MOTIP_ADAPTATION.patch` |
| 实际代码来源 | `LOCAL_REUSE.json`、`SOURCE_MANIFEST.json` |
| StreamVGGT 权重 | 官方 `lch01/StreamVGGT`，revision `f9ba55b1955bc4f34337c51142158a9aa2862c7f`；`WEIGHT_SOURCE.json` |
| 权重校验 | 根目录 `weights/VERIFIED.json` 才表示完整 LFS SHA256 校验通过；仅下载进度不算 |
| 参数量 | 总计 2,318,069,666；可训练 1,127,473,546；冻结 Backbone 1,190,596,120；未使用的官方 track_head 不装入模型 |
| CPU 验证 | 26 项通过，最新 `consistency_fix_v4/FIX_CPU_TESTS_V4.xml` / `.log`；旧 18 项收据保留 |
| 实例统计 | 根目录 `INSTANCE_AUDIT.json`：1457 扫描的缓存帧，最多 45 Thing IDs/scan、30/frame，无跨帧语义类别冲突；不代表完整未缓存 ScanNet 的上界 |
| 数据协议 | 根目录 `DATA_PROTOCOL.json`；3162 train clips、1652 val clips，全部四帧有序唯一、Context/Target 不相交 |
| GPU 作业 | 历史 88433 预检失败；最新专项复验 88457，`consistency_fix_v4`；只验证数值行为，不执行训练 |
| TensorBoard | `validation_v1/run/tensorboard`；服务端口见 `TENSORBOARD_SERVICE.json`，提交前可能还没有 GPU 事件 |
| Checkpoint | **预期** `validation_v1/run/checkpoint_latest.pt`；必须检查文件及完成收据，不能把预期路径当作已有产物 |
| 因果性 / 一致性 | 最新 `consistency_fix_v4/run/{train_0,train_1,train_2,val_0,val_4,val_10}/*.json` 和整体 `COMPLETE.json`；原始 raw allclose 及正式验收结果分列，标准见修复说明 |
| 长度工程检查 | `validation_v1/run/LENGTH_SMOKE.json`，1/2/4/8/16 帧真实 RGB KV/累积检查；不声称已验证长序列质量 |
| 完整 GPU 更新 | `FIRST_OPTIMIZER_STEP.json`、`MODULE_FORWARD_PROFILE.json`，含峰值 / 耗时及参数 family 更新证据 |
| Overfit / 量化结果 | `EVAL_*.json`、`COMPLETE.json` 或 `FAILED.json`；主指标 predicted IDs，Oracle 单列；仅固定训练场景不等于验证集结果 |
| 正式训练 / 测试 | GPU gate 通过且检查可视化后再推进。当前无正式 Slurm Job、正式训练 Checkpoint 或验证集主指标 |

主要新模块：`backbone.py`、`reconstruction.py`、`objects.py`、`identity.py`、`model.py`、`rendering.py`、`losses.py`、`training.py`、`evaluation.py`、`logging.py`、`gpu_preflight.py`；数据和指标从旧流式接口独立复制，处理新 VOID 预测及未标注 Thing 的 Ignore。没有导入旧理解分支。

预检配置：4 Context + 4 Novel，1024 tokens/frame、16 children/token、100 queries、256 ID words+NEW，冻结 FP32 StreamVGGT，重建 2048×12、原生颜色分支×6、对象维度256 / 4 layers、MOTIP 6 layers；AdamW lr1e-4、betas(.9,.95)、wd.05、grad clip1，单 A6000，固定两扫描 256 updates。Loss 权重及模型参数见 `config.py`；这是小样本过拟合配置，不代替正式 4-epoch/global-batch8 配置。

仍待验证 / 完成：六片段专项数值复验已完成并通过，详见 `consistency_fix_v4/RESULT_CHECK_ZH.md`；仍未完成：渲染坐标尺度、透明度与匹配的真实数据效果；四帧完整 Backward/AdamW 的显存；单帧 masks 和自由运行跨帧身份；正式训练器/恢复、多卡和全验证集评测。单帧无平移的 metric Novel 相机尺度目前不可辨识，渲染相机 gauge 与旧 metric-Omega 协议的可比性必须显式说明，不允许用 Target RGB 校正。S2GS 官方仓库为空、Camera Head cache 修复、MOTIP 相对年龄饱和和静态身份不回收均已在架构文档说明。

本次用户明确授权“持续检查到修复复验结束”；除此之外，后续提交仍遵循 `/space/mawb/AGENTS.md` 的默认核对规则。后续接手应先读真实收据，保留当前进度；不要因为本文件写着“待验证”就重复提交任务。
