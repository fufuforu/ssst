# 给网页端GPT的阅读任务

请以本目录源码为依据，区分实际实现、设计意图和未验证假设。先读README、ARCHITECTURE_ZH，再对照baseline/ome_update源码。不要把运行脚本提交或短测通过当成最终效果成功。

优先讨论：

1. 当前OTAM用图像特征更新对象query，同时用anchor源像素图像特征与query计算membership；这在对象关联和空间token更新之间形成什么联系？本轮保持这个设计，不同时引入membership消融。
2. 预测ID驱动的OME推理与GT身份teacher forcing训练之间有多大差异？错误ID会怎样污染同对象历史？怎样诊断更新失败来自路由还是融合？
3. 只按Thing ID分组、membership软加权、XYZ位置编码与小残差门，能否在重复追加下稳定融合？背景/Stuff保持独立累积有什么后果？
4. 空间和颜色value分别交换，更新后只重新解码heads、anchor与radius不变，是否足以校正几何？哪些历史属性还需要更新？
5. update全部追加与full选择性追加必须分开判断。full的特征残差代理能否表达新增内容？阈值、至少保留一个和不剪历史的策略有哪些限制？不要假定这是像素误差监督。
6. 持续追加可能产生重复高斯，双向更新未必降低memory；请分别讨论质量、token数、时间和身份一致性。
7. 理解梯度隔离、mask渲染detach、离散ID路由等是否与代码一致？不要声称gsplat提供了直接Ks梯度。
8. 1860正式评测如何与SIU3R/88791同口径比较？不要把1625内部clip均值、PQ/AP50替代All6五指标，也不要把近似S2GS协议当作者精确复现。

推荐代码：objects.py → identity.py → model.py → ome.py → reconstruction.py → training.py → formal_eval_1860/selected_metrics.py。

请指出有依据的实现风险和建议的最小对照，不需要同时引入多个新模块，也不要从一两个训练loss就判断模型能否泛化。
