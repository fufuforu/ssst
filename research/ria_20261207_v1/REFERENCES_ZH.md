# 参考工作与设计取舍

已阅读论文正文、官方README与下述可用关联代码。参考文件与SHA收据保存在reference；不把参考方法的监督、GT几何输入或完整架构直接移植到本实验。

| 工作 | 论文与官方代码 | 核实机制 | 对RIA的影响 |
|---|---|---|---|
| MOTIP | https://arxiv.org/abs/2403.16848 ; https://github.com/MCG-NJU/MOTIP | ID字典提示、历史轨迹条件解码、可重复NEW；runtime_tracker提供多种分配协议 | 保留原Explicit ID词表与训练监督。本基线是简化prototype transfer，并非原MOTIP Transformer；不顺便换Hungarian |
| AutoSeg3D | https://arxiv.org/abs/2512.07599 ; https://github.com/AutoLab-SAI-SJTU/AutoSeg3D | 论文LTM融合query亲和与BBox IoU编码、confidence gate、Hungarian；STM距离调制注意力、LTM恢复；官方instance_merge含track/buffer路径 | 借鉴特征/几何融合和证据置信；本轮不引入bbox监督、额外Loss、track buffer或Query更新，避免改变基线 |
| OnlineAnySeg | https://arxiv.org/abs/2503.01309 ; https://github.com/yjtang249/OnlineAnySeg | voxel hashing查询共享空间，按共同可见部分计算双向包含比例，融合语义/几何特征；见MaskGraph.query_mask_under_visible_part与voxel_hashing | 局部对应与双向软覆盖，重视部分可见性；不把无交集硬判为新物体。原方法依赖重建深度/位姿，本轮只用预测GS，不能照搬其可靠性假设 |
| EmbodiedSAM | https://arxiv.org/abs/2408.11811 ; https://github.com/xuxw98/ESAM | geometric-aware query lifting、双层解码、query向量合并；论文使用bbox、contrastive和semantic辅助任务；代码OnlineMerge用query affinity×空间相似与Hungarian | 借鉴每物体有限维表征及批量匹配；遵守现有监督限制，不引入bbox/contrastive Loss，不改A2理解 |
| S2GS | https://stdcoutzrh.github.io/projects/s2gs/ ; 官方论文已存reference/S2GS_paper.txt | 因果几何与语义双分支，query级对比训练；在线cosine prototype匹配和EMA更新、未匹配初始化 | 作为语义prototype关联参照；本轮保留原ObjectMemory与当前Scene Memory，不再维护空间EMA。官方项目页仓库 https://github.com/stdcoutzrh/S2GS 在本次查询时明确显示“This repository is empty”，没有可读官方实现；不声称核验了其未公开代码 |

官方HEAD（2026-12-07获取）：AutoSeg3D `0da18380e04ca769c61ce7d1096bc80e44ab8164`，OnlineAnySeg `152466e318f8220bcc6838c03e340cce2f2153b8`，ESAM `188fc6de44f7577fecec2d69b75c7adbd9992251`，MOTIP `ffc0e905ac196a603027eca8d18fb0dff48c8bcc`。初次README/部分文件通过API固定提交读取；API限流后使用官方main归档，HEAD再次核对，实际下载文件SHA另记。第三方文件只用作研究参考，保留原版权信息。

## 此前诊断约束

独立旧ExplicitID诊断发现：700个可靠且有正确历史候选的Query中原Top1为696/700，冲突子集117/117；214个此前可见却无可靠预测历史，27/700被gate判NEW。旧简单center/overlap几何策略在128个内部窗口没有稳定收益，Overlap总体下降，不能把训练集净修正当泛化证明。

旧性能对比被SAM RGB LRU跨组缓存污染，G0首先运行、其他组复用RGB导致时延不公平。本轮专门清理该LRU、所有组同样warmup并循环平衡顺序，observer关闭单独测真实step；所有训练组共享一次冻结前端提取，避免训练输入漂移。

旧NEW Gate训练后曾与继承阈值不兼容，本轮不忽略这个风险：沿用正式89557阈值，不用1860校准；同时输出NEW P/R、正确匹配被gate拒绝及条件排序，负面结论完整保留。B1/B2只隔离gate输入来源，训练后语义参数仍可能使不同组gate数值不同，不能伪称逐组输出固定。

## 几何证据的边界

局部几何相似是预测GS下的代理证据，不等于真实3D对应。透明、稀疏、低覆盖退回语义。邻近支持内Child对应差且特征不相容才形成不一致代理；不采用“无重叠所以不同物体”的规则。此保守策略可能使B3对空间完全分离的新物体缺少增益，这是可报告限制。
