# RIA：Reconstruction-aware Identity Association

实验根 `/space/mawb/ria_20261207_retry1`，与 OME Admission 完全分离。所有主动写入、临时目录和缓存均在本目录；数据、89557 权重、官方 teacher 和固定 renderer 只读复用。原实验、调度作业和 GitHub 分支均不修改。

## 研究问题与对照

| 版本 | 初始化和训练 | 关联 | NEW |
|---|---|---|---|
| B0 | 原89557 step4172，零新增更新 | 原 Explicit ID | 原语义 gate |
| B0c | 同一89557，身份模块继续训练4epoch | 原 Explicit ID，同预算公平对照 | 原语义 gate |
| B1 | 同一89557，同预算 | 语义Query查询关联Spatial Token，历史与当前同时融合 | 仍只读原始语义匹配统计 |
| B2 | 同B1 | 加Child GS局部对应、双向覆盖与Token几何特征 | 同B1 |
| B3 | 同B2 | 同B2 | 显式加入可用几何证据 |

主要配对为B1−B0c、B2−B1、B3−B2；B0c−B0衡量继续训练效应。B0原结果保留于reference/BASELINE_89567.json，另外重新运行B0以验证协议重放。该研究是单seed探索，不把B1−原B0的全部变化归因于重建特征。

## 因果输入与场景状态

严格顺序为：当前RGB→原重建/A2局部分割→原局部NMS与竞争裁剪→RIA关联→原冲突分配→原Scene Memory/GS-aware双向OME更新。当前记录的临时channels全零，仅供关联前元数据；当前Membership来自原局部分支。历史重建Token、channels和GS元数据直接从当前`model.scene_records`读取，没有第二套空间历史或几何EMA。历史语义ObjectMemory保持原实现。

历史物体的语义原型仍按原投影历史观测均值形成；每个历史ID以Scene Memory中该ID独立soft channel作Membership查询其空间Token。当前物体使用自身独立sigmoid Membership，不在不同ID间归一化。无支持时空间残差为零。

GT只在训练监督和预测完成后的离线标注中使用，不传给step、RIA、GroupEncoder或几何匹配。推理不读GT相机、GT深度、GT实例。Novel RGB只进入原独立因果辅助相机路径，不进入任务场景。

## 网络与局部匹配

B1：原256维语义投影作为query；独立LayerNorm+Linear把2048维Spatial Token投影到256维key/value；attention logit为语义query·key/√256+log(Membership)。池化后通过零初始化线性残差加回语义投影，再归一化计算跨物体cosine。当前和历史共享同一池化模块。残差零初始化，使所有新组初始关联回到原基线；不改变原Object Query本身、分类或Membership。

B2：原冻结OME GaussianGroupEncoder与3D RoPE复用同一实例和权重；采用所有当前/历史GS的公共因果scene_frame，不按物体独立对齐。每物体取Membership≥0.05、opacity mass>0.01的最多16个父Token，按membership×mass排序，保留每父全部16个Child GS。至少3个有效父Token才使用几何。

局部证据包括current→history和history→current软空间覆盖、Child GS局部最近距离核、冻结OME Token query投影加GroupEncoder投影并经公共3D RoPE后的特征相容性、局部空间×特征联合对应及邻近支持内的不一致量。对每个当前父Token，在最近两个历史父Token的32个Child中查找对应；不是全局质心或BBox IoU。距离以公共scene radius归一化，核带宽由GS scale确定并限制在0.05..0.25。使用两方向覆盖最大值判可用，允许部分可见。

几何修正是7→32→1 MLP输出的0.25·tanh有界cosine残差，末层零初始化。缺少重叠、透明、支持不足返回不可用，不构造伪中心，也不硬拒绝身份候选。所谓“不一致”仅为有邻近支持时Child对应与特征同时差的代理证据，不声称是真实物体差异；相机/深度误差仍可能影响它。

B1/B2：原语义projection、历史语义prototype、cosine六种统计量和原gate MLP计算pNEW；融合特征仅改变条件Existing排序及原冲突赢家分数。NEW列与pNEW保持原语义路径。训练中语义projection/gate可学习，因此不同组训练后的pNEW可能不同；隔离要求指输入路径，不承诺不同训练组输出相同。

B3：在原gate logit上加8→32→1零初始化MLP残差，输入为最佳融合候选的7项几何证据及可用候选比例；整行无可用证据时残差严格为零。阈值沿用0.18864953517913818，不用正式集重新校准。历史空时必为NEW。原稳定argmax、每ID一赢家、冲突败者NEW、ID不回收和词表溢出报错完全保留。

## 训练锁定

冻结89557所有其他模块，包括teacher、学生相机/深度、重建、A2理解、GS-aware OME与GroupEncoder。四个训练头从相同原身份权重复制，同一seed42新模块初始化，语义projection、log_scale、原gate都继续训练；B1/B2/B3分别增加相应身份模块。参数容量差异必须披露，不追加未授权容量消融。

原8337训练窗口，2Context+2Novel，4epoch，每rank一个clip，8rank全局batch8；相同DistributedSampler(seed42、drop_last=False)与补齐方式，共4172更新。AdamW lr1e-4，betas(.9,.95)、eps1e-8、矩阵weight_decay.05/其他0，原5% warmup+cosine schedule，梯度平均后范数裁剪1。

冻结前端以原因果顺序、BF16 autocast运行，一次提取同时供四头训练，保证每次更新输入、GT字典随机排列和采样完全相同。前端eval避免冻结模块的训练态差异；四组一致。第一帧没有历史，第二帧关联发生在OME之前，因此两Context的关联输入不需要读取第二帧OME更新后的场景。训练历史仍为原teacher-forced GT词表/监督channel；推理改用自身预测状态，暴露差距保留并诊断。

严格复用原身份NLL + instance-balanced association + balanced gate BCE及其1/0.5系数，外乘lambda_id=.1；首帧不进入ID Loss。其余原重建、分类、mask、Novel RGB/深度Loss在全部相关参数冻结后对本次身份参数无梯度，故不做无效反向或新增Loss；保留2Context+2Novel数据与辅助相机遍历。没有几何监督、额外对比Loss、GT几何或重训前端。

8rank真实门禁包括严格checkpoint加载、零初始化各组与B0逐位相同的GS/Query/Membership/ID/RGB、三步优化、梯度同步和冻结参数哈希不变。只有所有收据通过才进入正式训练。每100更新和epoch边界保存两代原子恢复checkpoint，包含四头、optimizer、各rank RNG、epoch/offset；不覆盖正在提交的封存源码。

## 评测与专项诊断

正式1860固定窗口、2Context+4Novel，FP32，沿用89567 AnySplat-style学生预测相机协议、同一renderer与原float PSNR/SSIM/mIoU/T-mIoU/T-SR。分别Online与Final Scene、Context2/Novel4/All6。不做长序列，不在评测集选阈值。

固定状态：B0自由推理形成候选、原语义历史与关联前Scene Memory，五个头查询同一输入，并只记录各自假设分配；只有B0更新场景。首帧空历史各头一致。该两帧设定可直接隔离关联头贡献，但不代表长历史。

闭环：每组从空场景独立运行，使用自己的预测ID和原OME后续状态，输出原质量指标。固定状态与闭环分别报告，不能把OME间接影响全部解释为直接关联能力。

预测后按原source-supported匹配标注Query，可靠子集要求类别正确、局部Mask IoU≥0.5；未知单列。历史ID只有观测全部可靠且GT唯一才进入pure候选集合，污染和缺失候选单列。Existing准确率分母是存在可靠正确历史候选的当前可靠Query；另外报告条件Top1、正确Top1被gate拒绝、错误候选。

NEW真值按第一帧GT可见集合确定首次出现，独立于历史预测是否成功；在可靠当前Query上报告TP/预测NEW/真实NEW及Precision/Recall。另计此前可见却缺失可靠历史候选、错误新ID、存在正确历史仍新生、错误并入其他纯净历史ID。冲突按照原生产分数记录同GT/不同GT/未知winner-loser来源，不能把同GT赢家切换当误合并。所有分母与失败例保留。

每窗口保存完整诊断trace（预测分数、候选、几何证据、离线标签）、压缩semantic/instance预测、逐窗JSON和hash。计时另跑observer关闭的真实两Context step，所有组相同warmup、相同清空SAM RGB LRU策略、循环平衡执行顺序、CUDA同步与峰值重置；仪器化评测耗时单列。报告identity参数字节、零新增空间历史字节和CUDA峰值，不把共享原始模型参数算新增开销。

按physical scan配对bootstrap1000次给出Existing和NEW差值95%区间；同时汇总原指标和运行开销。单seed/部分可见标签限制须保留。B0重放偏差超PSNR.02、SSIM.001、mIoU/T-mIoU.002、T-SR.005则标BASELINE_MISMATCH，不生成成功COMPLETE。

## 作业与记录

train.sbatch：源封存→实际GPU runtime gate→8rank三步训练gate→verify_gate→四组4172更新。evaluate.sbatch依赖训练afterok；summary.sbatch依赖评测afterok，验证覆盖/基线后生成SUMMARY与中文分析。失败收据、日志、optimizer恢复和已完成报告保留，不因最终文件缺失重复全部实验。

GitHub独立分支`research/ria-20261207`，目录`research/ria_20261207_v1`。同步代码、协议、验证收据、作业记录和完成后结果分析；不上传模型、optimizer、数据、环境、第三方整仓或大量逐窗预测。原始完整记录保存在服务器。

遵守/space/mawb/AGENTS.md提交后一次有界接收核对并停止轮询；用户下一次通知后再检查。GPU/训练/结果状态只依据实际收据，不把RUNNING当门禁通过。

## 89599失败后的工程修复

原门禁及评测驱动遗漏89567使用的torch.use_deterministic_algorithms(True)，作业环境也遗漏CUBLAS_WORKSPACE_CONFIG=:4096:8。重复推理的首帧重建即不一致，正式训练更新为0。独立retry1恢复上述推理设置，在GPU门禁增加B0对B0_REPEAT控制并逐组重置相同RNG；全部逐位相等断言保留。四组训练仍共享一次冻结前端，训练算法和预算不变。模型源码逐字节未改。修复后GPU证明必须看新收据，不仅凭代码推测通过。
