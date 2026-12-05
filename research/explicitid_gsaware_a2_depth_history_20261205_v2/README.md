# v2：A2 Query + ExplicitID + GS-aware + Depth/History

按正式训练前核对要求修正v1。[逐项配方与参考实现对照](training/RECIPE_COMPARISON_ZH.md)是阅读主入口，附原A2实际训练调用链、AnySplat固定commit及S2Tok论文依据。v1未训练、旧实验未改。

**CPU检查已通过。GPU结论必须读取服务器本版preflight/RECIPE_GPU_GATE.json。** 预备的8×4090流程按GPU preflight→生成数值/梯度/显存报告→fresh正式训练顺序执行；失败不进入正式训练。这个源码快照本身不代表GPU已经通过或模型已经训练完成。

- 恢复真实A2超点：SAM + 未覆盖XYZRGB KMeans，共同生成动态Thing Query；Stuff由当前语义特征均值+两个seed+LayerNorm初始化。无固定100槽Fallback，无单独Stuff位置表。原lift/pool源码逐字复用，实际A2训练config与来源SHA附在reference中。2048维对象分支与逐帧因果处理是当前模型的既有适配。
- RGB L1/SSIM/计划LPIPS在五对上等权：Scene1→Context1；Scene2→Context1、Context2、Novel1、Novel2。没有history_context_weight。
- Depth MSE在三个Context渲染对上均值×0.1；默认detach=False，无平均深度归一化，无alpha过滤；学生参考端也训练。按用户要求选有效教师confidence最高30%。官方encoder使用>quantile(.3)，实际约70%，该差异明确保留而非误称完全一致。
- 历史/当前global Context Mask共用global_mask_loss与因果mapping，在两个非重复全局对上均值，沿用BCE/Dice和原语义权重。首帧local已监督，不重复添加同一全局Mask。Mask梯度不得进入GS/相机/深度/OME。
- 训练相机不变：预测Context+GT-Aligned Novel。默认评测额外预测Novel相机，重复因果Context相机/K核对后直接scale1；保留`--camera-protocol gt_aligned`及独立输出目录。Novel RGB不生成GS/对象/OME/场景记忆。
- 保持1024×16/帧、固定NEW阈值0.18864953517913818、GS-aware、2Context+2Novel、8337训练窗口、4epoch/4172步、8卡及原学习率/其他损失。没有新增Admission、Geometry-aware ID、深度平滑或自动权重调节。

|入口|链接|
|---|---|
|Config|[config.py](training/source/streamid/config.py)|
|Query/原A2池化|[objects.py](training/source/streamid/objects.py)、[a2_superpoints.py](training/source/streamid/a2_superpoints.py)|
|三Context深度/渲染对|[additional_supervision.py](training/source/streamid/additional_supervision.py)|
|完整训练step和梯度审计|[training.py](training/source/streamid/training.py)|
|模型/OME/ExplicitID|[model.py](training/source/streamid/model.py)、[ome.py](training/source/streamid/ome.py)、[explicit_identity.py](training/source/streamid/explicit_identity.py)|
|两类评测相机|[evaluation_cameras.py](training/source/streamid/evaluation_cameras.py)、[evaluate.py](evaluation/evaluate.py)|
|真实8卡预检/训练|[train_distilled.py](training/source/streamid/train_distilled.py)、[preflight_then_train.sbatch](training/preflight_then_train.sbatch)|
|GPU通过门禁|[verify_preflight.py](training/verify_preflight.py)|
|CPU源码对照/实际train step/隔离/因果/两类评测|[validate_recipe_cpu.py](training/validate_recipe_cpu.py)、[收据](training/RECIPE_CPU_VALIDATION.json)|
|核心代码合集|[CORE_CODE_BUNDLE.md](CORE_CODE_BUNDLE.md)|

GPU报告记录原始和0.1加权深度Loss、geometry_head梯度探针及与RGB比值、参考端梯度、所有模块梯度/clip前范数、动态Q、allocated/reserved峰值。静态对照说明先准备，真实GPU报告在正式训练启动前生成。没有用CPU渲染fixture代替CUDA验证。

正式指标源码、1860窗口、All6主范围与Online/FinalScene沿用近似S2GS v4；本轮不额外提交完整1860评测。预测相机使用Novel RGB，仅估计相机，因此与GT-Aligned相机条件分别报告。S2Tok仅借鉴新旧观测共同渲染监督，不是未公开训练代码的精确复现。

快照不含权重、数据、缓存或optimizer。服务器绝对路径需映射后才能在其他环境运行。TensorBoard默认关闭，保留JSONL。
