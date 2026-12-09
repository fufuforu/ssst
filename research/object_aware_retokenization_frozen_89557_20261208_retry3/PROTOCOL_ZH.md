> 最新用户决定：接受已观察到的小幅SSIM基线重放偏差，SSIM保留原阈值和实际差值作告警，不再阻断；PSNR、理解、冻结参数、梯度等检查保持。旧文档中“SSIM必须过原容差才能训练”的描述由本指令覆盖。本轮同硬件R0是主要比较参考，偏差原因不作已确认结论。有效作业89642；此次修改在PENDING并hold时完成，未改运行中源码。

# 冻结89557：Object-aware Retokenization实验协议

本协议按用户最新指令替代此前全模型联合微调计划。独立根目录：`/space/mawb/object_aware_retokenization_frozen_89557_20261207_v1`。

## 固定原模型与可训练参数

共同起点为89557最终step4172，SHA256 `3c14205e702b505b73db0ea6348ed6ab9db0090fe333581dc61ebd1d9574a062`。不使用已取消89616的任何微调权重、优化器或RNG；旧R0仅训练73步，记录保留供审计，不纳入正式结论。

所有原有参数均冻结：StreamVGGT teacher、学生相机/深度头、逐帧重建前端、A2理解、Explicit ID、原GS-aware OME、原Gaussian Decoder及其几何/颜色输出头。冻结模块保持eval模式；不启用RIA，不改变推理阈值、相机规范、1024Token×16Child GS前端和ID词表。

仅以下新增独立参数可优化：

- `ome.fusion.*`：独立新融合层，初始化为89557原OME参数的复制，拥有独立存储，不与原OME共享Parameter。
- `ome.anchor_query.*`：按固定种子20261207初始化的新Anchor Query位置/radius映射。

原OME保留在原路径，用于R0/R1及固定预算探针，永远不更新。新融合层复用Gaussian Group Encoder结构和3D RoPE，负责重新组织后的几何与Color Token融合，属于新增Retokenization模块。参数白名单是唯一可训练范围。

## 关键梯度要求

`requires_grad=False`只冻结参数，不用`no_grad`包围训练中的新融合、最终Gaussian Decoder或Renderer。最终渲染RGB/深度/LPIPS仍通过冻结的Decoder和Renderer向新增Token/融合层反传。

原前端和离散Anchor/容量计算无须保留参数梯度；预算探针为no_grad。新融合的权重autocast cache局部关闭，防止共享推理探针造成的缓存污染，bf16及checkpoint一致性检查保留。

训练沿用原RGB、SSIM、LPIPS、历史与当前回渲、Novel、深度一致性以及原理解/ID/蒸馏Loss定义和权重。冻结参数导致某些Loss成为常数是本阶段预期，不为强行训练而修改理解分支的既有几何梯度隔离。特别地，原Mask几何detach保持，不能因参数冻结而绕开隔离。

当窗口没有可重组物体时，记录实际无替换/无压缩情况，通过零梯度图边保持各rank同步，不伪造非零学习信号。

## 实验组与公平性

|组|场景维护|本阶段训练|
|---|---|---|
|R0|89557原GS-aware OME + 全累积|0步；固定基线|
|R1|89557原OME + Error-After可靠重复Thing筛选|0步；固定筛选对照|
|R2|重新分布Anchor + 物体级特征融合替换；匹配R1预算|只训练新增模块4172步/4epoch|
|R3|同R2，但有效空间支持覆盖动态确定容量|只训练新增模块4172步/4epoch|

R0/R1无新增可训练模块，不为凑齐更新数训练原参数。R2/R3所有原始预测、ID和预算探针保持同一89557权重，因此固定样本上的R1预算不随新模块训练改变。

R2权重另运行`R1_at_R2_weights`和`R3_at_R2_weights`：前者必须与独立R1逐窗口指标及Token完全一致，用作冻结实现的强校验；后者控制新增融合权重，隔离容量分配机制。独立训练R3则评估动态容量与新融合适配的组合影响。

R2与R1主要比较逐窗口相同Token预算；透明/无可靠空间支持的回退必须显式记录，不将其伪装成严格匹配。所有窗口全量结果、匹配窗口数量和回退数量同时报告。

旧Error-After允许筛选Stuff，当前R1必须保留Stuff、新ID、模糊成员，只筛选可靠重复Thing的当前Token。因此补充该冻结R1，旧1553.9Token结果仅历史参考。原始9300份冻结结果保留，不重复训练；当前重渲染用于补齐LPIPS、新保护规则、统一硬件计时和验证实现一致性。

## 重新表征机制

该机制继承已验证的物体感知实现，但融合参数与原OME严格分开：

1. 独立sigmoid Membership可靠路由，显著Thing成员恰一个，最大质量>=0.05、最大/次大差>=0.01；ID0有效。对任何新ID支持成员保护，Stuff、未观测历史物体和不可靠关联保持原记录。
2. 使用因果历史与当前预OME Token解码的Child GS，过滤非有限/无效/opacity<0.01几何，体素去重。粒度`max(median(parent_radius)/3,2*median(child_scale))`，避免只按原GS数量或包围盒体积决定容量。
3. R2容量=该物体历史Token数+同一冻结Error-After探针保留的当前Token数；R3在支持到Anchor最远距离<=1.5体素边长时停止FPS，上限为该物体源Token数。新radius从局部支持计算。
4. 新Anchor通过局部软池化初始化几何/Color Token，结合Gaussian Group Encoder、Anchor Query和同一scene-frame 3D RoPE查询该物体全部历史与当前源Token，重新生成特征。
5. 用新Token替换该物体原有可靠Token，重新经冻结Gaussian Decoder生成每Token16GS，刷新Anchor Radius、几何元数据和全通道Membership，断言主Object ID保持。

实际融合输入是预OME历史+当前信息；原OME仅作预算探针，不先更新后再叠加新融合。无有效支持时全部保留并记录fallback，不删除物体，不凭GT补几何。

## 训练与checkpoint

- R2/R3均从同一原89557和相同新模块初始化开始；同8337训练窗口、2Context+2Novel、4epoch/4172更新、8rankbatch8、seed42与DistributedSampler顺序。
- 原学习率/LPIPS/几何Loss时间表在新模块预算内共同启动。AdamW、betas(.9,.95)、eps1e-8、参数衰减/梯度裁剪沿原配置，优化器仅包含新增参数。
- 训练完整两Context因果场景，重组压缩场景实际进入历史/当前/Novel渲染监督，不做仅推理压缩。
- 每rank保存新增参数对应optimizer分区及RNG；rank0只保存`new_modules.pt`，同时记录原89557来源/hash与冻结张量摘要。原模型不重复写入checkpoint。
- 恢复时核对原冻结摘要、仅新模块key集合、world、优化器分区和RNG。不在新方案中恢复旧全模型微调checkpoint。

## 必需验证与终止条件

CPU：原18项身份/几何/容量/因果性回归；bf16 checkpoint/非checkpoint前向与梯度回归；专项冻结测试要求原OME和Decoder逐位不变、旧参数无梯度、新参数存储独立且有梯度并更新；完整89557模型CPU逐位核对所有原checkpoint张量及训练白名单。

GPU：原renderer前向/梯度有限差分验证；专项冻结和AMP合约；8rank R0/R1零训练重放；R2/R3各8rank三步独立预检，覆盖LPIPS阶段，要求真实压缩、历史/RGB/Novel渲染Loss到新模块梯度、冻结Decoder输出的非零反向hook、旧参数全程无梯度；完整旧张量在预检前后及正式训练前后SHA256相同；新模块确有参数变化；新模块与分区优化器checkpoint回读；真实RGB-only自由推理含LPIPS及同预算对照。全部门禁通过才训练正式R2/R3。

任何工程故障记录FAILED并停止，不降低分辨率、减少监督、改变Loss、放宽检查或恢复原模型参数训练。

## 评测与结论边界

原1860ScanNet窗口2Context+4Novel，pair SHA256 `0f130b5e958e377b3e8c9ce3dd2b0afec738b513ab210f8b62da16ed00eb01a7`。训练和推理不使用未来观测更新当前场景，无GT几何/GT实例输入自由推理；原GT Mask/ID仅用于训练监督和评分。

报告Online Context、Final Context、Novel、Online All、Final All的PSNR/SSIM/LPIPS(VGG v0.1，[-1,1])、mIoU/T-mIoU/T-SR；累计Token/GS/场景字节、backbone KV、端到端step（含预算探针）及扣除覆盖审计时间、allocated/reserved峰值；逐物体容量/支持与解码覆盖；全OME未压缩参考与重新表征后Context0历史回渲质量。

六条评测路径共11160报告。R0验证原89567预设容差；全量完成后才生成汇总。physical-scene聚类bootstrap2000次，单训练seed；不把窗口当独立物体/场景样本，不推断长程稳定性，不套用32帧标准。R1_at_R2_weights必须等于R1。

本阶段R2/R3新增模块接受监督训练，R1没有新增模块；结果检验的是“在固定原模型上训练新表征机制”的可行性，不声称等价于无需训练的选择算法比较。

所有新写入仅在独立目录；不触碰RIA。资源优先13节点8×3090，所有组同硬件。按服务器AGENTS.md，提交后单次接收核对并停止轮询，实际GPU通过/结果必须看后续收据。


## 基线数值重放修复

冻结版retry1恢复原正式Admission评测已使用的确定性算法策略与CuBLAS workspace配置；不改权重、模型、Loss、样本、预算或门禁容差。初始重放仍必须通过才训练。


## 确定性算子兼容修复

仅以stable sort(...).values[...,1]替代三维scale median(dim).values；不更改统计定义。严格确定性仍启用，新增CPU数值等价及CUDA全支持生成+反向合约。


## 分布式指标修复

所有rank在日志聚合前交换字段schema并构造相同顺序的并集，缺失诊断按有效计数求均值，不填零。梯度同步和优化器数学不变。无物体窗口仍合法；不删样本或强迫物体匹配。旧失败聚合metrics失效，保留各rank原始收据。
