# Object Query Propagation V3

范围：独立于B2的四帧流式场景理解实现。只改变对象传播/监督及Admission接口；数据manifest、重建Decoder、颜色Decoder、空间初始化、相机与深度、几何更新、语义Token GRU保持B2。100个持久槽位，瞬时Proposal最多100；槽位不回收，不进行推理匹配。

## 论文与官方代码依据

- MOTR，ECCV2022：https://arxiv.org/abs/2105.03247 ，https://github.com/megvii-research/MOTR/blob/main/models/motr.py （ClipMatcher.match_for_single_frame）、models/qim.py。TALA固定历史身份，newborn-only匹配；Decoder传播，QIM进行时间聚合。原作以GT/IoU筛选训练track并对消失track退出，本实现不采用这些GT路由和退出机制。
- TrackFormer，CVPR2022：https://arxiv.org/html/2101.02702 ，https://github.com/timmeinhardt/trackformer/blob/main/src/trackformer/models/detr_tracking.py 。旧embedding与新query联合self/cross attention；训练继承track_ids。原作含track NMS和短期reID，本实现不采用。
- MOTRv2，CVPR2023：https://arxiv.org/html/2211.09791 ，https://github.com/megvii-research/MOTRv2/blob/main/models/motr.py 、models/qim.py。保留proposal先验并统一传播，不必退回纯learned object queries。这里沿用SAM/预测点云和A2超点证据，不加入YOLOX、不改变重建初始化。其论文训练部分采用预测confidence传播以暴露FP/FN；我们同样不以GT匹配结果控制传播，但不采用离场退出。

## 前向顺序

1. 当前RGB/K -> 冻结Omega/SAM -> B2循环几何适配与1024候选Spatial Token -> 原12+6层Decoder得到16 GS/Token；更新候选Semantic Tokens。历史Spatial Tokens保持原B2更新和临时no_grad几何解码。
2. 沿B2掩码筛选、SAM mask pooling、预测3D中心及超点/语义证据初始化Proposal Queries。只把active历史Query与Proposal拼接；统一3层Object Decoder，self-attention互相竞争，cross-attention读取当前语义图和有3D位置编码的候选/历史场景Token证据。原100槽位中的inactive槽不参加attention。
3. 历史Query按原槽位/ID继承；predicted visibility门控其残差更新，预测相机下中心在视锥外时门为0；无GT、无历史RGB。不可见不删除，不清空分类或实例身份，仍参与全场景理解。场内遮挡依赖learned visibility，不声称由视锥判断解决。
4. Proposal由独立novel-birth head与objectness head判断接纳；阈值后按预测分数填空槽。跨Query竞争及newborn-only负样本学习抑制重复，不加入推理Hungarian、pair Affinity或对象GRU。满100槽位拒绝新增并记overflow，不替换历史对象。
5. 更新后的历史Query+接纳的新Query成为唯一Memory集合。Historical/Candidate GS均关联此集合；可靠existing GS在同一slot对应的历史GS集合内查几何冗余；new/stuff/uncertain走原全局策略。新对象降低阈值但不无条件放行。Spatial Token接纳与Object接纳独立。Solo Proposal关联只供发现监督和诊断，不用于Candidate-to-Persistent重映射。
6. 合并接纳的Spatial Tokens、重解码全场景、保留完整四帧BPTT。Memory不存GT、原图或GS。

## 监督：不改变推理路由

独立criterion维护slot->GT instance和category，只由实际接纳的Proposal及本帧监督匹配建立；一经绑定不覆盖、不重匹配，出视野仍继承。当前GT减去有效已绑定历史槽位构成newborn集合；只有Proposal与该集合做训练Hungarian（类别+渲染mask BCE/Dice）。曾出现但未成功接纳/绑定的GT不在排除表，允许后续重发现。

所有Proposal（包括预测拒绝者）参与newborn发现、类别/渲染mask理解；未匹配者为no-object及birth负样本。每帧独立birth BCE和objectness BCE，因此首帧或空Memory也有梯度。监督绑定表只在criterion中维护，不写回State或改变任何accept/gate。历史理解使用固定映射监督全部已观察前缀，包含不可见对象的历史视角；类别标签不因当前不可见变为背景。可见性用本帧GT是否可见监督。身份对比损失保留。

## 验证与记录

结构测试覆盖GT隔离、身份继承/不可见保留、拒绝后重发现、拒绝Proposal梯度、birth独立于Spatial Admission、slot满、无Proposal、保存恢复、四帧末端到首帧梯度。真实GPU preflight使用原manifest真实四帧、1024x16、全宽模型、BF16，检查loss/梯度finite和更新，实际无GT推理、TensorBoard原重建/语义mIoU/实例AP/全景PQ指标及新对象统计。工程或数值错误为失败，短训Precision/Recall不作准入。

新指标：new discovery/birth TP/pred/GT、Precision/Recall、duplicate birth、slot identity consistency、panoptic ID switches、visibility gate、历史query更新norm、已有/新增/stuff/不确定Spatial Token接纳率。发现率按计数汇总；GT不足或分母0记录分母而不编造成功。duplicate用Proposal初始化支持mask的GT归属审计，避免one-to-one匹配掩盖重复。

禁止自动正式提交；B2作业88226和所有原文件不修改。
