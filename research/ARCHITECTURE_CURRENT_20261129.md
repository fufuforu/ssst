# 当前模型结构：A2 原生重建 × B2 / V3 / V4 理解机制

这是供网页版 GPT 讨论结构的主入口，替代2026-11-28入口作为“当前方案”的定义。历史代码保留用于对照；它不等于目前执行的网络。

当前决策：**RGB＋已知内参K；位姿和深度由已适配的冻结VGGT预测。暂不做uncalibrated / RGB-only再适配。先确定场景表征机制，再讨论进一步放开相机条件。**

代码包：[object_query_a2_screen_20261129](object_query_a2_screen_20261129/README_ZH.md)。完整实验说明在该README，但讨论结构应先按下面的源码顺序阅读。本文不宣称GPU已验证，不将提交作业或CPU测试通过当成模型结构/效果已经正确；没有确定最终胜出者。

## 1. 必须先读的真实入口

1. [screen/model.py](object_query_a2_screen_20261129/screen/model.py)：`QueryModel.forward`，三种理解分支如何接入同一场景、状态传播和Gaussian关联；`make_config`给出真正生效的配置覆盖。
2. [screen/native.py](object_query_a2_screen_20261129/screen/native.py)：`load_a2`、`Provider`、`SceneDecoder`、`LiveReconstruction`，实际加载什么权重、视觉/几何/颜色条件如何走、历史Spatial Tokens如何更新。
3. [screen/online.py](object_query_a2_screen_20261129/screen/online.py)：`OnlineScene.step(image,k,state)`，逐帧推理实际保存什么，生成接口是否接收GT。
4. 对照三版的 `objects.py` 和监督文件，见下一节。
5. [screen/joint.py](object_query_a2_screen_20261129/screen/joint.py)：恢复A2的重建目标、完整BPTT、联合更新与流式一致性门禁。

**不要把包内 `variants/*/b2/model.py` 或 `b2/factory.py` 当作当前主网络。** 它们是保留的旧实现/依赖；当前入口是 `screen`。每个独立子进程通过PYTHONPATH选择某版 `b2.objects`、监督、loss和state接口，而不使用该版旧重建主流程。

配置：[原实验协议](object_query_a2_screen_20261129/protocol.json)；[B2生效理解配置](object_query_a2_screen_20261129/effective_configs/b2_screen.json)、[V3](object_query_a2_screen_20261129/effective_configs/v3_screen.json)、[V4](object_query_a2_screen_20261129/effective_configs/v4_screen.json)。原variant配置仍有旧 `dim=256`，但 `make_config`将Spatial维度改为2048；理解维度保持256。生效配置是发布时从相同Config类构造的阅读辅助，不取代源码。

## 2. 三种理解机制具体差什么

| 项目 | B2 | V3 | V4 |
| --- | --- | --- | --- |
| Object Query初始化 | SAM/预测几何候选 | SAM/预测几何Proposal | 100个可学习初值，仅序列首次使用 |
| 跨帧更新 | Affinity分数、推理Hungarian、匹配后GRU融合 | 历史＋Proposal联合Decoder，Query交互，历史身份继承与可见性门控 | 固定100个槽位传播，Self/Cross Attention读取当前/历史Token，按占用/可见性控制更新 |
| 扩充对象Memory | 学习Birth和空槽分配 | Proposal的学习Birth/Objectness与空槽分配 | 没有显式Proposal或硬Birth；固定槽位持续学习，置信度表示占用 |
| Gaussian关联 | 每个子GS的独立sigmoid关联 | 每个子GS的独立sigmoid关联，同一组持久对象Query | 每个Spatial Token对100个对象＋2个Stuff做softmax，16个子GS共享父Token的概率 |
| 身份监督 | 原候选/匹配/融合监督及bootstrap | TALA式：历史GT绑定继承；Proposal只匹配当前未被有效历史Query表示的GT | 固定槽位监督绑定；历史绑定继承，未绑定槽位匹配未表示GT；绑定不由占用置信度决定 |

这比较的是完整理解方案，不只是“Object Query自身的接纳”。V4还改变了关联粒度与概率归一化，不能把其差异都解释成初始化方式。

直接源码：

| 部分 | B2 | V3 | V4 |
| --- | --- | --- | --- |
| Query更新与关联 | [objects.py](object_query_a2_screen_20261129/variants/b2/b2/objects.py) | [objects.py](object_query_a2_screen_20261129/variants/v3/b2/objects.py) | [objects.py](object_query_a2_screen_20261129/variants/v4/b2/objects.py) |
| 监督 | [bootstrap.py](object_query_a2_screen_20261129/variants/b2/b2/bootstrap.py) / [losses.py](object_query_a2_screen_20261129/variants/b2/b2/losses.py) | [supervision.py](object_query_a2_screen_20261129/variants/v3/b2/supervision.py) | [supervision.py](object_query_a2_screen_20261129/variants/v4/b2/supervision.py) |
| Mask/分类目标 | [memory_losses.py](object_query_a2_screen_20261129/variants/b2/b2/memory_losses.py) | [memory_losses.py](object_query_a2_screen_20261129/variants/v3/b2/memory_losses.py) | [memory_losses.py](object_query_a2_screen_20261129/variants/v4/b2/memory_losses.py) |

分类头为18个Thing类别＋背景；2个Stuff Query单独建模，组合为20类全景语义。V4的固定槽位编号不自动等于正确的实例身份。V4不使用SAM初始化Object Query，但共享Spatial Token初始化仍使用SAM/超点，因此不能说整条V4不使用SAM。

## 3. 共同的原生A2流式重建（联合版本）

```mermaid
flowchart TD
    A[前一帧与当前帧 RGB + 已知 K] --> B[冻结适配 VGGT: 特征 深度 相对位姿]
    B --> C[位姿串接到场景坐标]
    B --> D[当前帧 SAM/超点与预测几何]
    D --> E[新增1024个 anchor queries]
    H[历史2048维 Spatial Tokens] --> F[拼接历史Token与新Query]
    E --> F
    B --> G[原生多层特征混合与几何 K/V]
    A --> R[RGB patch + Pluecker ray 颜色 K/V]
    G --> I[12层原生几何 Decoder]
    F --> I
    I --> J[6层颜色 Decoder + 原生GS heads]
    R --> J
    J --> K[全部场景GS 每Token16个]
    I --> U[理解特征与语义Token更新]
    U --> Q[B2 / V3 / V4 对象机制]
    Q --> M[GS或Token到对象关联 + 类别]
    K --> N[RGB/深度/实例Mask/语义渲染]
    M --> N
    I --> H
```

首帧双帧输入重复自身；没有未来图像。GT内参K允许作为输入；GT位姿、深度和场景Instance ID只进入监督/评价，不用于实际Query传播或接纳。位姿已经由VGGT预测，目前不是“GT相机外参输入”的模型。

实际加载已完成4172步的A2任务权重，冻结资产另按原验证路径加载；原4096行几何/颜色槽位取前1024行，16子GS输出头不变。保留12层几何、6层颜色、2048维输入、多层特征混合、原生eye token和RGB＋射线颜色分支。没有把旧256维重建瓶颈、后来新增的相机头、depth adapter或appearance GRU当作“原生A2”。

`SceneDecoder`：新Query用原生槽位、anchor位置/半径/采样RGB和视觉/SP特征构造；历史Query直接继承上一步2048维几何Token。二者共同读取当前因果双帧上下文。历史anchor的中心/半径沿用，GS可由更新的Token重新解码产生变化；不要误读成每帧都在优化/移动anchor参数，或把历史GS当成固定不变的最终联合实现。

Spatial Admission完全关闭，不执行冗余剔除。四帧严格为1024→2048→3072→4096个Spatial Tokens，16384→32768→49152→65536个GS。Object Query槽位上限100、语义维度256、四帧完整BPTT。**关闭Spatial Admission不等于关闭B2/V3的Object Query接纳。**

场景状态保存历史几何Token、anchor与对象/语义状态，不保存持久GS；前端另保留一帧RGB用于双帧输入。`OnlineScene.render`提供RGB/深度和理解地图。

## 4. 不要混淆的两个执行阶段

| 阶段 | 重建 | 历史几何 | 训练内容 |
| --- | --- | --- | --- |
| 当前短筛选 | 加载A2并冻结，一次生成共同缓存 | 每帧固定GS累积；不重解码历史 | 只训三版理解头、语义更新和Query机制 |
| 后续联合Preflight | A2权重初始化后可训练 | 历史2048维Token传播并重新解码全场景 | 重建＋选中理解机制，八卡两个真实更新 |

冻结筛选的GS缓存是控制变量，不是最终流式重建网络的定义。筛选原生Spatial Tokens仍为2048维；三版读取完整同一输入，V4在理解分支内投影到256。共同头和空间投影的初始化在相同种子下哈希匹配。

64个训练场景、24个独立验证场景，每版两个种子，各128次更新。比较PQ/AP、发现/重复与身份指标，并记录训练子集拟合；不按不同定义的训练loss排名。原码[train.py](object_query_a2_screen_20261129/screen/train.py)、[metrics.py](object_query_a2_screen_20261129/screen/metrics.py)、[select.py](object_query_a2_screen_20261129/screen/select.py)。短筛排序不等于完整训练的最终潜力；不明确时只叫暂定候选。没有自动提交正式四epoch训练。

## 5. 结构讨论时应保留的限制与问题

- 这是A2模块的流式适配，**不是完整离线A2的全序列等价复现**。因果双帧、位姿串接、槽位裁取、当前帧支持点初始化、历史Token递归均改变了条件。源码设置首帧原生解码一致性门禁，不代表已经证明全序列质量。
- 原生重建历史Token目前没有显式可见性更新门控；Object Query的可见性门控与它是不同机制。可以讨论不可见历史几何/颜色漂移及如何验证。
- 前一帧/当前帧VGGT相对几何串接到全局坐标，需讨论位姿漂移、全局anchor与局部视觉几何条件的一致性。
- 全保留GS会导致重复几何、透明度叠加与计算增长；用无Admission版本先建立控制，不把重复GS问题误归因给Object Query。
- V4共享父Token关联概率，可能限制子GS边界表达；V3/B2独立sigmoid关联表达力与重复归属风险不同。
- 生成不看GT，不等于训练不能用GT监督；不要把监督匹配/TALA绑定误写成模型推理路由。
- 旧速度优化全流水GPU A/B出现不一致，不能直接称为已验证。当前路径不调用旧贡献mass快捷分支，必要的loss-only组装省略另设固定输入的梯度/指标门禁。

## 6. 对照A2原生代码与历史实现

A2原生相关实现已在同一仓库：

- [anchor_geometry.py](shared_stage_a2_runtime_20261128/model_code/native_scannet/anchor_geometry.py)：原生anchor Query构造。
- [native_scannet/core.py](shared_stage_a2_runtime_20261128/model_code/native_scannet/core.py)：多层特征混合、原生模块与训练基础。
- [querysplat.py](shared_stage_a2_runtime_20261128/model_code/third_party/native_querysplat/scripts/models/querysplat.py)：RGB/ray K/V、几何/颜色Decoder与GS激活。
- [instok_metric_omega.py](shared_stage_a2_runtime_20261128/model_code/tokengs/models/instok_metric_omega.py)：已知K的VGGT适配接口。
- [sprecon/model.py](shared_stage_a2_runtime_20261128/source/sprecon/model.py)：SP初始化及结构投影hook。

历史对照：[2026-11-28 B2/V3/V4快照](CURRENT_B2_V3_V4_20261128.md)。其中的旧相机头、256维压缩和Admission不能混入当前“恢复A2＋全保留GS”的结构描述。

## 可直接给网页版GPT的阅读要求

请先读本页，再读 `screen/model.py`、`screen/native.py`、`screen/online.py`、三版 `objects.py` 与监督文件；复述实际计算图，区分冻结筛选与联合流式网络、已实现代码与待验证假设。重点讨论持久Spatial Token/Object Query、身份/新对象发现、关联粒度、历史漂移和可检验的消融。保持RGB＋已知K，不提前扩展到uncalibrated。不要仅凭历史README、槽位编号或CPU测试就认定当前机制正确或某版更优。

本次为源码阅读快照：不含权重、数据、样本缓存或环境。运行路径保留服务器原始绝对路径；它不是开箱即用部署包。发布来源及文件SHA见 [PUBLICATION_MANIFEST_20261129.json](PUBLICATION_MANIFEST_20261129.json)。
