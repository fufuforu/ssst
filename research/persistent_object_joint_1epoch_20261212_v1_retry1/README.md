# 三组八卡一 epoch：门禁夹具修复版

先阅读 [FIX_REPORT_ZH.md](FIX_REPORT_ZH.md)。旧全模型八卡门禁已完成，但跨组校验因自然历史关联为0阻塞，正式训练未开始。本版本不改变生产模型或训练，只补充受控GPU更新分支覆盖，复用源码完全一致的旧全模型证据。新补充测试通过后自动开始三组正式训练。

自然RGB推理与受控分支测试分别记录。受控测试不是模型自然关联能力或实验结果。实际源码、数据和预算以下文为准；工作流以 SUPPLEMENT.sbatch → VERIFY_GATES.sbatch → TRAIN.sbatch → SUMMARY.sbatch 为准。


本目录是独立实验，不覆盖旧 P 系列、权重或结果。详细交接见 [SERVER_CODEX_HANDOFF_ZH.md](SERVER_CODEX_HANDOFF_ZH.md)。

| 组别 | 机制 | 额外 updater |
| --- | --- | --- |
| A | P0：逐帧 A2 SAM/Superpoint Query，再做 Explicit ID | 无 |
| B | Persistent Observation/Persistent Query 解耦；继承语义监督与唯一状态提交；共同 q_base 直接写回 | 无 |
| C | 与 B 相同，q_base 后增加 gated residual | 2,506,753 参数，输出层零初始化 |

三组共享官方预训练 StreamVGGT teacher（冻结），从相同的新任务权重开始，联合训练 student camera/depth、重建、Object Decoder、Explicit ID 和 OME。这里的“从零”指任务权重新初始化；不是从随机权重训练视觉 teacher。**不加载 89557 或 B0c 任务权重**。

每组 8 张 RTX4090，完整 8337 个训练窗口，DistributedSampler seed=42，global batch=8，1 epoch=1043 次更新（末尾补齐7次窗口）。使用原始完整重建/理解目标，单独设置一 epoch 的 warmup/cosine/LPIPS 时序，三组相同。它不是原四 epoch 调度的第一 epoch 截断。

B/C 的历史 q_base 为可靠当前观测的加权聚合与读取当前图像后的历史 Query 各占一半；新生 q_base 为当前观测。C 的 residual 输出层零初始化，CPU 已验证 B/C 初始输出一致。A/B 衡量整个 persistent pipeline，B/C 才隔离额外 updater 的作用。

复用旧三组全模型八卡三步门禁（全目标梯度、参数变化、冻结 teacher、多卡同步、故意破坏后的 checkpoint/optimizer/RNG 恢复、RGB-only 因果推理）。补充B/C各八卡受控更新分支测试，再由CPU核对旧24个rank及新16份contract、三组共同初始化和生产源码一致性。全部通过后自动开始三个独立正式训练。CPU回归通过不代表补充GPU门禁通过。

训练保留 StageA48 的 0/100/300/500/1043 曲线，最终独立 holdout12 与固定4/8/16帧序列诊断。mIoU/T-mIoU/T-SR 为主要理解指标，并报告 PSNR/SSIM/LPIPS 与实例/身份诊断。不更改验证窗口、重建预算或指标聚合。各 rank 分片推理后按原始逐帧/物体权重聚合，不平均各 rank 的均值。末尾自动汇总三组结果。

CUDA 全梯度路径包含 grid_sample backward，依照原始全训练禁用严格确定性算法约束。固定 seed、数据顺序和共同初始化，不能据此声称多次 CUDA 训练逐位可复现。checkpoint 门禁检查的是保存值、优化器状态和 RNG 的精确恢复。

只保留每组最新成功提交的完整恢复 checkpoint，旧实验不清理；门禁 checkpoint 在恢复与推理全部成功后删除。Teacher 只读且不存入 checkpoint。TensorBoard 关闭。所有缓存、临时目录和输出均位于 /space/mawb。

源码入口：`joint_model.py`、`source/streamid/persistent_decoder.py`、`train_joint.py`、`joint_eval.py`、`verify_gates.py`。`CODE_SNAPSHOT.json` 固定所有执行源码；`SUBMISSION.json` 记录 Slurm 依赖；`reports/RESULTS.json` 与 `reports/METRICS.csv` 在正式训练全部成功后生成。
