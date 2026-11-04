请基于本分支的当前InstTok pipeline协助撰写论文。先完整阅读`PAPER_READING_INSTTOK_ZH.md`，再按入口逐项读取实现和`paper_records/instok_20261104/SOURCE_INDEX.json`，不要按仓库历史类名猜测当前方法。

第一步先输出：实际模型数据流、Stage A/B训练过程、GT信息使用边界、理解query的注意力输入、重建到理解的梯度截断位置、当前五组消融的差异。给每个关键结论附源码路径/函数；对类替换和实际调用链做核实。

特别核实：`OldA4GeometricObjectLayer._read_anchor`返回零特征增量；理解query通过图像memory交叉注意力和自身自注意力更新，重建特征主要参与后续语义读出，几何另参与状态更新。不要把它写成理解query读取重建token的跨分支交叉注意力，也不要宣称理解反哺重建。质量头和语言头没有启用。

然后拟定论文叙事、贡献候选、方法公式、实验表和局限性，并根据我提供的目标会议/篇幅开始写作。明确区分源码事实、正式完成指标和待验证假设；不足以支持的贡献请指出。表格只填写有FORMAL_COMPLETE/RESULTS证据的结果，缺失标为待完成。证据快照截至2026-11-04 11:49，不是实时状态。

注意生成只输入Context RGB+已知K；GT位姿用于渲染监督/评测。Target6包含Context2+Novel4，另列Novel4。深度指标按SIU3R官方scale+shift口径；渲染器与SIU3R仍有实现差异。不要编造超过SIU3R的结论、引用或消融收益。先给出代码审读结论，再写论文正文。
