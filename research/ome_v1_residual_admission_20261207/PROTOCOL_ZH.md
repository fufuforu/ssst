# OME V1：冻结权重的剩余重建需求 Admission

## 任务与代码边界

本次使用89557最终step4172权重，仅推理；不引入可学习头、不训练、不修改旧实验。基线是89567完成的1860窗口评测所用模型，而非已清理的89529权重。模型权重、teacher、RGB与标签校验见ASSET_VALIDATION.json；原源码SHA见BASE_SOURCE.json。

原有重建/理解分支、A2动态Query、ExplicitID分配/词表、GS-aware双向OME参数与计算均保留。仅修改source/streamid/model.py推理step的OME之后：调用新增admission.py筛选当前记录；历史记录保持已完成的更新。每个候选先参与原OME，即使最终未接收也能向历史传递信息。Stuff原本不参加Thing-ID OME，仍然如此；其Admission单独处理。训练入口未接入Admission。

附加控制器是普通Python对象，无模型参数、无state_dict键变化。原Model未挂控制器时行为保持原样。实验所有组使用相同精简scene_frames调试记录，避免拒收Token仍被调试副本占用；ID原型记忆与backbone KV不做压缩。

## 顺序与Token评分

1. 输入当前RGB；原因果backbone预测当前相机/K、学生深度与teacher置信度；原Query、渲染过滤和ExplicitID关联不变。
2. 用全部当前候选执行原GS-aware双向更新，得到更新后的历史与候选Token。
3. 仅解码历史Token，通过原Renderer在当前预测视角联合回渲RGB、depth与alpha。Error-After使用更新后的历史，Error-Before使用更新前的历史；二者均不混入当前候选。对像素p定义需求：

   D(p) = clip(max(L1_RGB(p)/0.08, |log(z_hist/z_pred)|/0.10, (1-alpha_hist)/0.50), 0, 4)。

   深度项仅在学生深度有效、teacher置信度最高约30%、历史渲染深度有效且alpha>0.05时使用。深度不可靠时由RGB/alpha提供证据；不读GT深度/位姿/K。当前RGB可以用于推理期残差，不属于GT几何信息。
4. 一次性解码所有候选的16个Child GS，批量投影均值和协方差（复用gsplat torch投影与现有SH1颜色函数）。每个椭圆取9个高斯加权采样点，通过一次批量grid_sample读取D；权重为opacity×投影面积×采样权重×可见性。高置信度预测深度与Child深度log差超过0.25时，该足迹不提供可见支持。候选SH颜色与当前RGB的一致性exp(-L1/0.25)降低明显无效候选的收益。Token分数是全部Child支持的加权平均需求，而非原Token的pixel对齐误差。只做一次候选批量投影，不逐Token渲染；每种历史阶段只调用一次联合历史Renderer（内部复用RGB/depth与单特征alpha算子）。
5. 对非保护项按分数排序，分数×尚未覆盖比例>=阈值时接收。8像素网格、0.10 log-depth层和独立ID/Stuff路由组成临时覆盖账本，已接收候选按足迹权重逐步消耗同区域需求，防止重复覆盖。不同物体/深度层不相互消耗。最终数量由剩余需求和保护项共同决定，没有固定Top-K、固定接收比例或硬上限。阈值0须退化到全接收。

这是可解释启发式近似，不声称等于精确的逐Token边际渲染收益。大椭圆仅9点、局部透射/排序近似、预测几何漂移都可能影响评分，需要实验确认。

## 保守保护

新ID对应的显著成员Token全部接收，包括某新ID成员值>=0.05、但最大成员属于另一ID/Stuff的Token。已有ID/Stuff无可信历史路由时也接收。有效ID0不当作未知。Stuff使用两个独立路由，首次出现保护，已有Stuff可基于可见重建需求筛选。

最大成员<0.05、前两成员差<0.01、未关联/全零成员、近透明、没有可靠可见足迹（遮挡/出屏/投影失败）均保护，不把“看不到”当作“无新增信息”。预测深度低置信度时不做硬深度遮挡判定，依靠RGB/alpha；对象关联低置信度则保护。保护项绕过覆盖折扣，可能形成压缩下限，须报告其数量。没有改变或删除ID原型历史；不回收ID；256词表耗尽与OOM报告容量失败。

## 预设实验与预算

固定同一权重、数据、种子42、相机协议、推理精度与设备；无阈值调参训练。长序列阈值0.25/0.75/1.5全部报告，短窗口预设0.75，不事后挑最好测试阈值。

|组|选择依据|预算|
|---|---|---|
|All Admission|所有候选|完整预算参考|
|Random Admission|独立均匀随机分数|重放相同阈值Error-After逐帧接收数量|
|Geometry Admission|同路由更新后历史与候选GS中心距离/组空间尺度|同上|
|Error-Before|更新前历史回渲残差，候选仍用更新后Child GS|同上|
|Error-After / OME V1|更新后历史剩余需求+覆盖折扣|阈值动态决定数量|

All Admission在相同输入序列上必然完整增长，无法同时满足“全部接收”和低预算；因此作为质量/成本上限参考。四个压缩组作预算匹配比较。对照数量匹配只用于实验公平，不是OME V1推理算法。所有组执行同样的保护规则；保护超过目标时宁可超预算，记录超量。累计偏差>5%明确标记不匹配，不强行删新ID。各组Memory不同导致保护/OME不同是闭环算法真实差异。Error-Before在匹配数量下按前误差排序，与Error-After比较完整策略，不能将差异全部归因于单一误差来源。

## 数据与相机

短窗口使用已冻结val_pair.json全部1860窗口，每窗2Context+4Novel，保持近似S2GS v4原指标。长序列在同一审计快照中选择12个不同physical scene，取36个审计RGB/标签帧的最短连续编号跨度；按跨度排序选场景，不看预测质量；第8/17/26/35个位置留作4Novel，其余32帧为Context。STREAMS.json固定名单。长序列评测2/8/16/32 Context前缀；Novel不加入任务场景。两套结果分开汇总。

默认预测相机；辅助相机仍是已有的Context-first/Novel-after因果camera-only遍历。恢复live cache/RNG后继续流式Context，GPU门禁验证中途评测不改变下一帧GS。Novel RGB仅用于相机和评分，不用于Admission/OME/场景Token。辅助相机计算不计入流式step时间，与旧协议一致。无GT几何文件被实验runner读取；panoptic GT仅传入指标函数。

## 指标、门禁与结论边界

报告Online Context、Final Context、Novel、Online All和Final All：PSNR/SSIM、mIoU、T-mIoU、T-SR；逐帧新增与累计Token、GS数量、记录字节、backbone KV字节、step耗时及CUDA峰值allocated/reserved。PSNR/SSIM在float渲染而非保存JPEG上计算。T-SR仅为原规则下可见帧非空率，不是正确跟踪率。

两种误差组均诊断性计算before/after历史RGB L1，配对分析历史吸收效果。额外诊断回渲计入实际step时间，默认部署diagnostic_before_after=False只需一个历史阶段；本实验不把诊断开启时间当作单历史回渲部署速度。GT评分、辅助相机/Novel评测不计入流式step时间。所有组先统一热身；每组reset和empty_cache，避免跨组缓存污染reserved峰值。

CPU门禁：路由/新ID/Stuff/未知保护、动态阈值与重复覆盖、Child足迹定位及遮挡、真实Model/OME/ID全接收和阈值0逐位等价、reset隔离。GPU门禁：89557严格加载冻结、真实渲染下全接收/零阈值逐位等价、非零阈值实际打分与中途相机评测后继续流式逐位等价。2rank全部通过才正式实验；任何工程异常停止，不静默跳过。容量失败单独报告，禁止用缺失序列凑成功。

summary自动生成所有预设阈值的质量-规模曲线、增长曲线和分析文档。探索性判据预设为：32Context时Token减少>=20%，Novel PSNR损失<=0.3dB、SSIM损失<=0.01、mIoU/T-mIoU损失<=1个百分点，且12序列全部完成。这不是统计等效性证明。若更新后误差不改善或压缩保护下限过高，应如实报告，不以修改模型/重训替代本阶段验证。

资源记录：准备时整节点8×A6000无可用调度窗口，改用2×A6000以利用零散资源（仍可能排队），每个rank独立完整模型、独立场景分片；无DDP梯度或跨卡状态，组内硬件和指标协议一致。并行度只影响总耗时，不改变单场景算法或预算。
跨设备基线重放容差在运行前固定为PSNR 0.02dB、SSIM 0.001、mIoU/T-mIoU各0.002、T-SR 0.005；超出标记BASELINE_MISMATCH。
