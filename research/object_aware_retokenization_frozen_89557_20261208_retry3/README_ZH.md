> 最新状态：90041在2026-12-08 19:08:37失败，运行4:10:46，实际正式训练/评测均未开始。R0/R1八rank门禁及确定性/冻结梯度CUDA合约已通过；R2所有rank完成一次预检优化更新后，在指标汇总处因rank1无匹配物体少3个可选诊断key（107vs110字段）导致NCCL ALLREDUCE尺寸不一致，等待4小时后超时。旧聚合metrics不可信，不可据其0.811的冻结字段推断解冻；8份原始STEP_1收据均frozen/original_gradients_absent=1。独立retry3只修复指标schema对齐（全rank有序key并集+每字段存在计数），不改模型/Loss/优化器数学；新增使用真实失败数据的8进程CPU和8卡NCCL回归。正式训练仍为0，不继承不完整预检权重。全3090/4090分区等待单节点8卡，不再固定13节点。

> 最新检查（2026-12-08）：89642于02:58:19失败，运行24分21秒；R0/R1八rank门禁通过，冻结Decoder梯度及AMP GPU合约通过。R2在第一次优化更新前因CUDA median(dim)不支持严格确定性模式退出，正式训练更新0。新独立目录retry2将三个Child scale的median(dim)替换为stable sort取中值；数学和有限值输出相同，确定性模式、冻结参数及SSIM用户豁免均保留。新增确定性固定/动态Anchor与冻结梯度专项门禁，全部门禁通过后才训练。新作业号见SUBMISSION.json；旧失败目录完整保留，不恢复全模型微调。

> 最新用户决定：接受已观察到的小幅SSIM基线重放偏差，SSIM保留原阈值和实际差值作告警，不再阻断；PSNR、理解、冻结参数、梯度等检查保持。旧文档中“SSIM必须过原容差才能训练”的描述由本指令覆盖。本轮同硬件R0是主要比较参考，偏差原因不作已确认结论。有效作业89642；此次修改在PENDING并hold时完成，未改运行中源码。

> 最新范围：89630因R0重放SSIM超容差停止，训练更新0；诊断89635已保存PSNR最大差0.01382dB（容差内）和SSIM最大差0.00204（超过0.001）。第一帧已有差异；换原OME并不能消除全部差异。诊断的确定性测试因缺少CuBLAS workspace配置退出。独立retry1恢复原Admission正式评测的torch.use_deterministic_algorithms(True)和CUBLAS_WORKSPACE_CONFIG=:4096:8，不修改任何核心算法/权重或放宽容差；根因尚待实际重放验证。原883张量冻结及Decoder/Renderer梯度GPU合约已在89630通过，新流水线仍先验证R0/R1，失败则停止，绝不在基线失败下训练。新作业见SUBMISSION.json。

# 冻结89557的Object-aware Retokenization

当前目录：`/space/mawb/object_aware_retokenization_frozen_89557_20261208_retry3`。

用户最新要求：原重建/理解/相机深度/ExplicitID/原OME/Gaussian Decoder全部冻结，仅训练新增融合层和Anchor Query；通过冻结Decoder/Renderer向新模块的反向梯度保持。本目录不使用已取消89616的任何训练结果。详情见`PROTOCOL_ZH.md`。

R0/R1为89557冻结零更新对照。R2/R3仅新增模块各训练4epoch/4172步，原2Context+2Novel/8337训练窗口、原1860窗口2Context+4Novel评测，不做长序列、不含RIA。

关键文件：

- `frozen_common.py`：严格原权重加载/冻结，独立新融合初始化，冻结摘要和新模块checkpoint加载。
- `source/streamid/retokenization.py`：新模块`fusion.*`与原OME参数分离；物体支持覆盖、Anchor和特征生成。
- `source/streamid/model.py` / `training.py`：实际压缩场景监督，冻结方案专用梯度审计；原Loss定义和梯度隔离保留。
- `train_frozen.py`：仅优化新增参数，原参数无梯度、前后摘要逐位一致，3步GPU门禁与4172步正式训练。
- `verify_frozen_controls.py`：R0/R1零训练真实渲染及原基线重放。
- `eval_retoken.py` / `summarize_frozen.py`：全部质量/效率/物体覆盖/历史质量/预算配对；R1_at_R2_weights严格等同R1。
- `frozen_pipeline.sbatch`：完整门禁→零训练对照评测→R2/R3新模块训练/评测→汇总/发布。

状态：CPU回归/冻结/AMP检查见`validation/`；完整模型审计见`FULL_MODEL_FREEZE_CPU.json`；GPU和正式结果以实际收据为准。提交状态见`SUBMISSION.json`，不要从RUNNING推断GPU验证通过。

所有原参数逐位一致只在摘要及完成收据验证后声称；原teacher始终requires_grad=False，来源文件hash固定。冻结参数不等于给Decoder加no_grad：训练中Decoder及Renderer仍构建新Token所需梯度图。

最终输出：`results/SUMMARY.json`、`RESULTS_ZH.md`、质量/Token图、报告hash及COMPLETE；训练记录在`run/R2`、`run/R3`，仅新增参数checkpoint与rank优化器/RNG；控制组`run/R0`、`run/R1`明确0步训练。

GitHub目标仓库`fufuforu/ssst`，新分支`research/object-aware-retokenization-frozen-89557-20261207`，对应新research子目录。发布成功必须核对`PUBLISH.json`，当前认证缺失时仅保存本地commit及bundle，不把它当已同步。
