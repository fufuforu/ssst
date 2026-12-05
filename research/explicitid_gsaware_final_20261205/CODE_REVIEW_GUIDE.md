# 给网页端GPT的代码阅读与讨论指南

建议把本文件连同README和核心代码合集发给GPT，要求逐个定位到函数，区分代码已实现、实验已验证和待验证的假设。

## 阅读顺序

1. `training/source/streamid/config.py`和`training/EXPERIMENT.json`：先确认结构与预算。
2. `model.py`的`forward`、`step`、`training_scenes`：区分单帧特征/GS预测、预测身份分配、OME更新和因果快照。
3. `explicit_runtime.py`的`associate/runtime/assign`及`explicit_identity.py`的`training_clip`：追踪训练GT word与推理预测word的不同来源。
4. `losses.py`的`frame_loss/understanding_loss/teacher_forced_scene`和`training.py`的`step`：追踪监督、梯度和渲染相机。
5. `ome.py`、`gaussian_geometry.py`及vendor/s2tok/rope3d.py：追踪几何有效位置、同ID分组、双向更新及重解码。
6. `evaluation/evaluate.py`与`selected_metrics.py`：确认All6、两种渲染、类别集合、空类和实例配对口径。

## 数据与模块关系

```mermaid
flowchart TD
    RGB[仅Context RGB] --> Teacher[固定StreamVGGT教师与可训练学生几何头]
    Teacher --> Adapter[Adapter后图像特征]
    Adapter --> Recon[Spatial/Color Token与每Token16个GS]
    Adapter --> Objects[2048维对象Query与sigmoid membership]
    Objects --> Dedup[A2当前帧去重和竞争筛选]
    Dedup --> ID[显式投影相似度和NEW门控]
    History[仅预测的历史特征与word] --> ID
    ID --> Route[全局ID通道及类别票]
    Recon --> OME[GS-aware同ID历史Token双向更新]
    Route --> OME
    OME --> Scene[重解码并累积全部GS]
    Scene --> Render[因果前缀或最终场景渲染]
```

每帧全部1024个Spatial Token、每Token16个GS都追加；对象过滤不会删除重建Token/GS。Thing和两个固定Stuff通道使用独立sigmoid，不把query分布归一化为和1；同一GS同ID多个query取max。最终像素还经过阈值和竞争，不能将原始局部mask IoU等同最终全局mIoU。

## 显式ID公式与关键差别

投影历史特征按已预测word求均值原型，再与当前投影特征算归一化余弦；温度softmax给条件旧ID分布。六维统计量为最大cos、第一第二cos差、cos均值/标准差、条件分布归一化熵、log(1+历史word数)。NEW MLP给`p_new`，联合旧ID概率为`(1-p_new)*p(old|existing)`。

运行时先用固定`p_new > 0.18864953517913818`判NEW，再在旧ID中取最高条件概率；冲突按联合旧ID分数择优。它是显式门控的object-max式策略，不是原MOTIP把NEW和所有word一起argmax，也不是Hungarian。不要把门控阈值与原MOTIP的历史ID阈值0.1或对象置信度0.05混为一谈。

训练每clip随机GT-ID→word映射，同一GT跨帧映射不变；首帧目标NEW但首帧不计ID损失。GT匹配、同GT多query和GT历史属于teacher forcing，不是自由推理准确率。日志里的raw argmax ID指标与固定阈值后的指标也不同。

## 梯度边界

| 监督/路径 | 应训练 | 应隔离 |
|---|---|---|
| RGB重建 | 学生几何头、重建、OME/GroupEncoder | 离散ID分配与membership路由不传RGB梯度 |
| 局部/全局理解mask和类别 | 对象分支；ID损失训练显式头与对象特征 | GS、view、K、重建/学生/OME |
| OME注意力几何输入 | GroupEncoder权重可训练 | GS属性、有效中心、membership路由detach |

`training_scenes`每次append立刻解码并保存快照，禁止后续历史更新污染第一Context。GS有效中心是16子GS的opacity加权Weiszfeld几何中位数，不替代GS head原始Anchor/Radius；更新后刷新有效几何元数据。

## 值得讨论的问题

- 固定NEW阈值不进入loss，NLL与balanced NEW BCE是否导致概率尺度偏移？固定规则下旧对象误新建、NEW召回能否同时改善？应引用本轮训练日志，不把旧模型校准结果冒充新结论。
- 训练历史含同GT多个原始query，而推理历史仅保留A2筛选后的query，原型数量/特征统计如何变化？
- 显式ID冲突发生在同一GT的重复query还是不同GT之间？单看NEW总数不能判断正确性。
- 预测ID的错误会如何改变OME分组、类别投票和RGB？GS-aware下不可默认只换ID策略就保持RGB不变。
- GT教师路由训练与预测路由推理的差异有哪些？理解梯度隔离与RGB驱动OME是否符合预期？
- T-SR容许错误但非空mask、查询复用和不同指标独立配对，因此需要哪些ID延续、错误合并、误新建及遮挡重现诊断？

## 可直接给GPT的提示词

请阅读README及当前目录中的实际代码，按`RGB输入→特征/几何→对象query/membership→显式ID→GS-aware OME→渲染→损失`解释完整数据流。对每一步列出主要函数、张量维度、训练/推理差别与梯度边界。然后审查固定NEW阈值、训练/推理历史不一致、OME错误路由和近似S2GS v4指标的局限。请用源码依据区分确定事实与假设，不将历史独立模型成绩当作当前组合模型结果。
