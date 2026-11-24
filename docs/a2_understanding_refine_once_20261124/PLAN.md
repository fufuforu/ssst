# 冻结 A2：一次 GS refinement，理解条件对照

用户授权三组：R0原模型、R1观测与几何refiner、R2同结构加入预测理解。R0直接复用现有A2 epoch4 checkpoint和已安排的全量评测，不训练、不重复提交其评测。选择原4096×16、65536GS、256维理解版本；不等待epoch8续训或混入1024维新组。

分支 `research/a2-understanding-refine-once-20261124`；新运行根 `experiments/a2_understanding_refine_once_20261124_v1`。checkpoint `experiments/stage_a_20261123_v1/A2/B1/train/checkpoint_final_live.pt`，SHA256 `2eb83d98a12779bd763a99d632043f92f09c1d79c929cd8ad7211b90aba530fe`，进度4epoch/4172updates。基线完整评测根 `experiments/stage_a2_next_20261124_v1/baseline256_fresh4`：核对时导出87342完成、评分87343运行、汇总87344依赖等待。

## 本轮固定选择

|项|设置|
|---|---|
|refine次数|训练与推理均1次，不额外提交多次/参数扫描|
|冻结范围|A2重建、理解、VGGT、SAM全部冻结并eval；无LU损失；只训练新增refiner|
|预算|R1/R2各1epoch、1043更新、8337训练窗，原epoch_order(epoch4)补齐8344曝光；4GPU×micro1×累积2=global8|
|优化器|fresh FP32 AdamW，峰值LR1e−4，100更新线性warmup后恒定；betas(.9,.95)、eps1e−8；矩阵WD.05、向量WD0；clip1|
|重建监督|原Context2+Novel2训练视角；L1+.2×SSIM+.05×VGG-LPIPS+visibility，沿用原terminal重建目标，不新增语义loss或GT几何loss|
|输出|位置、opacity和SH-DC颜色残差；GS数、scale、rotation、高阶SH保持原值|
|公平比较|结构/参数量/初始化/数据序列/训练曝光/损失/优化器一致；R1语义槽置零，R2启用预测条件|

新增模块为随机初始化网络，因此单独明确采用上述LR和warmup，不冒充旧完整模型微调LR1e−5配方。没有复用GPU smoke权重；正式训练从同一新模块初值重新开始。这里只是一个固定预算机制探针，不承诺充分收敛或有效。

## 输入和误差对应

先由冻结A2仅从Context RGB+已知Context K产生GS、预测相机和理解。残差视图使用预测Context相机，所有GS/相机均为公共0.15units/m；GT姿态只进入训练监督/正式评测渲染。仅Context两视角的RGB、当前渲染RGB、RGB差、期望渲染深度、alpha、Plücker方向/矩组成17通道输入；3层32通道CNN编码。

逐GS将中心投影到Context，采样编码特征，以alpha及当前GS深度与渲染深度差的指数权重融合。另附深度差与可见性，共34维局部特征；当前GS23维。使用像素中心、align_corners=False；不将Token anchor的KNN冒充实际GS位置。当前实现是中心投影和软深度可见性，不是精确alpha×T贡献回传。

R2额外71维：预测Query投影32维、预测归属汇总的对象级编码观测32维、对象内相对坐标3维、实例尺度3维、置信1维。thing归属结合1−p(no-object)，保留top2并归一化；stuff保留feature而无虚构box。Query/membership/对象几何都detach。R1也计算冻结理解及相同条件模块后乘0，不改网络容量或初始化；无效Context支持的GS两组都回退原状态。普通组仍保留原A2模型已有的训练先验，不能称为完全无理解先验。

残差头7维且零初始化；位置每轴受GS最大scale及0.0015–0.015公共单位边界限制（最大10cm/轴），仅更新可见GS；opacity用保持[0,1]且零残差精确恒等的odds更新，DC颜色幅度上限RGB0.1。固定GS预算，不扩容Token或基元。

## 验证与解释

CPU测试覆盖等参数同初值、P0逐值恒等、像素中心投影、无可见性回退、属性限制、梯度隔离、真实理解条件扰动生效而普通组不变。GPU每组4卡两次真实更新：检查P0与正式A2 PNG重放一致（均差<0.1/max≤3 uint8）、可见支持、R2条件反事实、冻结参数内容/版本/梯度、DDP端点一致和参数实际更新。门禁失败阻断后续，不放宽阈值掩盖不一致。

导出和官方评分使用现有A2完整Context2/Novel4协议，1860窗/312扫描/142物理房间；Novel4主指标，Context2辅指标。报告R1−R0/R2−R0与关键R2−R1，房间配对Bootstrap10000次95%CI。RGB质量、对齐Depth、理解全数据指标、参数/耗时/显存一并保留。理解评测只是将固定预测membership在更新后GS上重新光栅化，没有刷新理解Query，不声称完整双向迭代。

单训练种子；R0与两组新增训练曝光/模块容量不同，不能将refiner−R0收益归于理解。只有R2−R1才能检验本配方中额外理解条件是否有用。没有承诺“理解帮助重建”，也没有把这轮设计为已经证实的双向互益。若R2不优于R1，应如实拒绝当前条件有效的结论。

两组新增模块均为66215参数。语义槽置零会使对应输入权重没有数据梯度，因此登记参数量相同不意味着有效优化自由度完全相同；本轮先检验额外预测理解条件的实用增益，严格语义机制归因仍需后续非语义/置换条件对照，未擅自增加额外训练组。
