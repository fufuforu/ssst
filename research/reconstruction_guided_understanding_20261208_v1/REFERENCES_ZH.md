# 参考工作：历史表征如何参与当前理解

已读上一阶段RIA最终报告、审核收据与交接；历史可靠候选存在时条件Top1已超过99%，当前Query可靠性和候选缺失更值得研究。本轮不重复Oracle实验。

| 工作 | 已核实机制 | 本轮取舍 |
|---|---|---|
| AutoSeg3D（arXiv2512.07599；AutoLab-SAI-SJTU/AutoSeg3D） | 论文3.3以距离调制的cross-attention把前帧物体表征注入当前Query；LTM/STM与空间一致性共同处理部分观测。官方instance_merge与multilevel_memory已有归档 | 在Class/Membership前使用有空间bias的历史交互；不继承其bbox监督、额外Loss或track buffer |
| EmbodiedSAM（arXiv2408.11811；xuxw98/ESAM） | 几何感知superpoint lifting、Query迭代refine、superpoint cross-attention+point mask双层机制；query merge与bbox辅助任务 | 保留现有A2初始化，新增历史Query仍通过当前观测Decoder；不添加bbox或contrastive监督 |
| OnlineAnySeg（arXiv2503.01309；yjtang249/OnlineAnySeg） | voxel hashing记录跨帧mask空间关系，按共同可见区域计算包含率，融合语义/几何判断合并 | U2/U3用当前视角的软可见支持，不将缺重叠硬判不同；无GT相机/深度的可靠性假设更弱，需保守过滤 |
| MOTR（arXiv2105.03247；megvii-research/MOTR） | 论文track query逐帧传播更新，检测新生Query与active track Query同时输入；官方qim.py更新特征/位置后cat初始Query与active queries。训练TALA和track dropping/FP机制不同于现有A2 | 借鉴双来源Query和共同Decoder交互；不沿用track ID继承或新TALA Loss；用现有当前source many-to-one监督新Query，以当前分类/可见性/NMS/竞争淘汰错误历史 |
| S2GS（官方论文reference/S2GS_paper.txt；stdcoutzrh项目页） | 因果双分支、view-independent query decoder和在线prototype关联，query级contrastive训练；先前核对官方仓库为空 | 固定其启发下的因果边界，身份模块使用实测B0c；不声称复现未公开官方实现，不加入contrastive Loss |

论文与官方来源沿用RIA已验证的副本及SHA，MOTR新增论文正文与README/motr.py/qim.py原文保存在reference。设计不将任何论文性能当作本方法实测证据；不把历史回渲视为精确GT。U系列新增模块与Object-aware Retokenization互不依赖。
