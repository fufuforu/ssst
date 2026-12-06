# 89529 交接：ExplicitID + GS-aware + A2 Query + Depth/History + 统一预测相机

更新日期：2026-12-06。本文对应实际训练作业 **89529**，不是旧89467，也不是多帧容量测试89532。

## 代码与运行位置

- 仓库：`fufuforu/ssst`，独立分支 `research/predcam-depth-history-89529-20261206`。
- 上传目录：`research/predcam_depth_history_89529_20261206`。从 README、CODE_REVIEW_GUIDE.md 和 CORE_CODE_BUNDLE.md 阅读。
- 正式训练目录：`/space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3`。
- 近似S2GS v4正式评测目录：`/space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_siu3r1860_20261206_v3`。
- 本次逐文件校验训练封存149文件通过；源代码原样复制，SOURCE_CAPTURE.json与FILE_MANIFEST.json提供来源及SHA256。原目录、作业与训练配方均未修改。
- 上传源代码、配置、运行入口、CPU/GPU验证收据和参考实现；checkpoint、optimizer、数据集、SAM/teacher/LPIPS权重和运行环境仍在服务器。

## 当前状态（一次检查快照，不是实时状态）

89529 RUNNING，`3dimage-17`，8×4090。8-rank GPU preflight已通过；读取日志时 step **1817/4172**，最近checkpoint **1750**，正式训练尚未完成。精确时间及状态见 `status/STATUS_AT_PUBLICATION.json`。不要将 `training/SUBMISSION.json` 中提交时的 `GPU_preflight_verified=false`、`formal_training_started=false` 当作当前状态。

89526曾在新相机诊断中漏传已加载的LPIPS而失败，正式训练更新0。已归档原尝试；89529修复仅为传递原perceptual模块，使用 `preflight_retry1` 门禁。GPU收据见 `training/preflight_retry1/COMPLETE.json`、`RECIPE_GPU_GATE.json`、逐rank `TRAIN_EVAL_CAMERAS_rank*.json`。rank0训练/评测pose与K差均为0，GT相机填NaN后训练有限，辅助Novel相机detach、任务场景不变、scale=1均通过。

## 固定训练配方

Fresh seed42；固定官方StreamVGGT teacher；学生camera/depth头可训练；任务模块与优化器fresh初始化，不恢复89467。8337训练窗口、1625内部验证、2Context+2Novel、8卡全局batch8、4epoch/4172更新；1024 Token×16 GS/Context帧。优化器、LR计划、蒸馏及其他原损失参数见 `training/source/streamid/config.py`、`recipe.py`、`train_distilled.py` 和EXPERIMENT.json。

1. Query按原A2真实调用链：SAM区域 + 未覆盖XYZRGB聚类（KMeans8）生成动态超点Thing Query，再追加2个Stuff；没有固定100槽Learned Fallback。保留独立sigmoid membership、many-to-one监督、A2去重和ExplicitID。原A2的lift/pool参考源码随reference保留，当前2048维因果解码器是必要适配，不声称复制原A2整个网络。
2. ExplicitID为显式历史原型关联与NEW门控。**NEW=0.18864953517913818在本轮训练前已固定，评测同值，不进行本轮训后校准。** 冲突择优保留一个历史ID，失败者NEW，不尝试第二候选、不回收ID；不是旧MOTIP Hungarian身份解码器。
3. GS-aware OME按因果先后更新。Context前端采用 `SequentialFrontModel` 逐帧完整BPTT；保持student camera KV梯度，不截断历史。正式89529没有启用容量试验的LPIPS checkpoint改动。
4. 普通RGB监督含历史回渲：Scene1→Context1；Scene2→Context1、Context2、Novel1、Novel2。L1、SSIM、按原计划启用的LPIPS各自在5对上等权均值；没有history_context_weight=0.5。
5. Depth Consistency在3个Context渲染对上均值；MSE×0.1，参考是学生预测深度，detach=False，教师置信度最高30%的有效像素，无alpha筛选、无平均深度归一化。最高30%是用户要求；AnySplat官方编码器quantile(.3)保留约70%，这项差异必须明确。
6. 历史与当前全局Context Mask共用global_mask_loss BCE/Dice与因果GT→word映射，两个非重复全局对统一聚合；首帧local监督不重复添加global项。Mask不更新GS/相机/深度/OME；RGB/Depth不更新对象/身份分支。GPU已核查隔离与真实梯度。
7. 不增加Geometry-aware ExplicitID、Admission、深度平滑、历史采样或其他新模块/权重。

## 本版相机机制：务必按当前源码解释

训练与默认推理共用 `evaluation_cameras.py` 的 `render_cameras_from_auxiliary`。Context/Novel位姿和K都来自现有因果StreamVGGT学生预测；训练step不读取GT位姿或GT K。辅助相机遍历顺序是Context-first、Novel-after，独立backbone-only、no_grad；在保留Context训练图前运行，保存恢复cache对象、模式和Python/NumPy/Torch RNG。Novel RGB只能用于辅助相机，不进入GS/OTAM/ExplicitID/OME或场景记忆。

辅助相机分支不反传；学生相机和深度仍由原Context回渲及蒸馏训练。重复Context pose/K一致则直接scale=1，不使用有符号平移均值比；不一致直接失败。默认训练/推理相机来源和代码路径一致，但训练2Context+2Novel、正式评测2Context+4Novel的长度分布仍不同。

这是 **AnySplat-style的因果StreamVGGT适配**，不是替换为AnySplat网络或复现S2GS完整训练。AnySplat官方训练主要Context自回渲，本项目保留既定历史/Novel监督。`training/RECIPE_COMPARISON_ZH.md`含原A2、AnySplat及S2Tok逐项参考；其中继承的旧标题/“默认关闭TensorBoard”文字应以本交接及实际rank0 Logger为准。

## TensorBoard

地址 http://192.168.1.240:6124 ，选择 `A2Causal_v3_PredCam_DepthHistory/.`。rank0直接写入 `/space/mawb/streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3/tensorboard/run`，没有JSONL桥接。先前服务增量读取停在33，训练事件一直写入；已重启服务并验证303→315增量恢复，训练未重启。服务入口/诊断位于 `/space/mawb/tensorboard_predcam_v3_20261206`，不在训练源码中。界面停更先比较 `run/metrics.jsonl`、events与HTTP scalar，不默认重启训练。

## 后续评测与接手步骤

本次没有提交新训练或正式评测作业。89529结束后先检查sacct、COMPLETE/FAILED、4172连续有限训练记录、最终checkpoint和8-rank优化器分片、1625内部验证收据，再按用户授权启动正式1860评测。

近似S2GS v4主表固定 **All6=2Context+4Novel**，同时报Context2/Novel4及Online/FinalScene，PSNR、SSIM、mIoU、T-mIoU、T-SR。默认AnySplat-style预测相机；GT-Aligned保留 `evaluation/evaluate_gt_aligned.sbatch` / `evaluate.py --camera-protocol gt_aligned` 独立输出，比较模型时相机和指标协议必须一致。当前没有本版权重的正式1860成绩，不能用旧模型表或preflight8样本当成本版成绩。评测CONFIG.json的training_job=null等字段是准备阶段元信息，不代表评测已经运行。

T-SR只要求所选固定预测ID在GT可见帧非空，类别无约束、跨GT允许复用；不是正确跟踪率。T-mIoU使用类别兼容固定ID，匹配规则独立，勿把T-SR变化直接等同关联变好/变坏。

容量作业89532/89534是独立诊断，不是89529训练配方：截至上次检查，A6000原版路径7Context+2Novel通过8样本×4更新，8Context在开启LPIPS时OOM；checkpoint方案尚在测试，89534真实8卡验证等待依赖。不能把单卡模拟ZeRO状态驻留的结果当正式单卡全GPU AdamW容量或最终混合长度训练结论。

提交后仅一次有界接收核对，然后停止轮询；用户通知“检查”再读取当前结果。不因旧文档RUNNING/PENDING状态重新提交，不自动修改正在训练的源文件。
