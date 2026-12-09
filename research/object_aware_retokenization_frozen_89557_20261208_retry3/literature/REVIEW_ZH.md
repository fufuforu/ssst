> 最新范围：原89557全部参数冻结，仅新增独立融合副本/Anchor Query训练；本综述中的追加训练混淆通过固定原参数及R1_at_R2_weights精确一致性校验控制。

# 相关工作阅读与设计取舍

原文、官方README与代码摘录保存在本实验`literature/`；`SOURCES.json`记录原文hash、arXiv版本与可取得的官方源码树commit。以下不是对相关工作全部能力的复现。

|工作|实际阅读来源|相关机制|本实验采用与边界|
|---|---|---|---|
|[ZipSplat](https://arxiv.org/abs/2606.05102)|v3，§3.2、§A.3及官方`zipsplat.py`|cosine k-means聚类均值初始化scene tokens；交叉/自注意力补回细节；颜色残差注意力；训练也使用压缩|采用可导特征池化后注意力融合、训练压缩场景。改用物体约束的预测GS空间支持。没有移植GeoCE/cone loss、TokenBA或多视图非因果前端。|
|[S2Tok](https://arxiv.org/abs/2610.08978)|v1，方法与官方`model.py`、已有vendored `rope3d.py`|持久spatial latent memory；读写与扩张分离；同一scene-frame空间RoPE；重新解码累积场景|直接复用已有3D RoPE和Gaussian Group Encoder组合。不同于沿旧token位置更新后选择扩张，改为对象表征整体替换。其学习Admission及策略梯度不是本轮内容。官方当前README仍标训练/评测代码待发布，不能把inference代码当完整训练实现。|
|[InsTok3D](https://arxiv.org/abs/2606.29513)|v1，§3、附录与官方README|anchor tokens生成局部GS；instance token通过分组建立物体实体句柄；同组共享语义并保留局部细节|物体身份约束局部表征维护；继续使用现有A2+ExplicitID，不复制其group softmax、不将GT内参引入本前端。其离线多视图分组与流式ID维护不是同一问题。|
|[OnlineSplatter](https://arxiv.org/abs/2510.20605)|v1，§3.2及附录D.3，官方项目页/仓库|对象级latent键值记忆；latent key和direction key分别支持外观几何/视角覆盖；按使用率及覆盖稀疏化|借鉴持续维护对象信息而非累积原始观测。使用预测GS支持而非额外方向估计器；没有引入XMem、单物体掩码输入或新几何Loss。其官方仓库当前只有简短README，机制依据为论文，不假称读到尚未发布的实现。|
|[ObjectGS](https://arxiv.org/abs/2507.15454)|v1，§3.2–3.3及官方`scene/base_model.py`|对象ID附着在Anchor上，voxel空间自适应生长/裁剪；Child GS继承对象ID；场景级joint splatting处理遮挡|采用对象不跨ID融合及显式Anchor/子GS membership维护。保留本项目独立sigmoid通道；不移植其离线点云ID投票、COLMAP初始化、额外语义Loss或场景优化。|

## 为什么不是直接平均、固定物体Token或只按GS计数

特征平均可能混合不同表面和观测误差，因此以新Anchor的局部空间池化初始化，再让查询读全部同物体源特征，配合Gaussian Group Encoder与共同scene-frame RoPE。此实现只用一层cross-attention作为第一阶段设计，不声称已找到最优注意力结构。

R3容量依据opacity有效支持的体素去重与覆盖距离停止，而不是GS总数或包围盒体积。重复观测不应直接增加容量；小物体也可因多部位/不规则表面需要更多Anchor。预测尺度/误差无法消失，因此粒度由稳健局部radius和child scale共同确定，并记录实际解码覆盖与质量。统一尺度等变仅证明坐标规范变化下的稳定性，不能证明对非均匀几何误差鲁棒。

## 对已有Residual Admission结果的解释

旧实验显示Error-After在相同预算下比其它选择策略好，但历史独立回渲L1变差。因此“选择分数有效”和“旧Token吸收新观测有效”不能混为一谈。本实验检验替换机制，报告全部正负结果；即便新方法优于旧冻结权重，也必须排除追加训练与预算不一致的混淆。

## 研究流程支持

文献核验参考`ml-paper-writing`技能；对照、采样单位与解释边界参考`scientific-critical-thinking`技能。研究证据仍来自本协议的实验收据及上列实际核验的原始论文，不把流程技能视为方法有效性的证据。

流程软件参考：Kassis, Timothy; Agarwal, Vinayak; He, Yuhuan; Patel, Darshil; Brueckner, Aubrey M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065)。题名与作者已从当前arXiv记录核验，见本地`SKILL_CITATION_VERIFICATION.json`。
