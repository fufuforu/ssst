# StreamVGGT两视图流式模型：基线与OME更新版

这份快照用于阅读源码和讨论设计。建议网页端GPT从本页、[架构说明](ARCHITECTURE_ZH.md)和[审阅问题](REVIEW_GUIDE_ZH.md)开始，然后核对代码。训练与评测是否完成要另看运行结果；本次上传不提供最终效果结论。

| 版本 | 路径 | 跨帧场景token更新 | 新token处理 |
|---|---|---|---|
| 基线 | [baseline](baseline/source/streamid/model.py) | 关闭 | 每帧全部追加 |
| OME更新版 | [ome_update](ome_update/source/streamid/ome.py) | 同Thing全局ID双向更新 | 全部追加 |
| OME完整版（代码分支） | ome_update中`ome_mode=full` | 同样双向更新 | 特征残差误差头选择性追加；尚未提交训练 |

两组都使用冻结的原始StreamVGGT教师、复制初始化的可训练camera/depth学生头、重建分支、直接图像特征对象分支和MOTIP身份解码器。没有进行membership输入的消融：membership始终从anchor源像素采样图像特征，与对象query计算，而不是直接读取重建anchor token内容。

实际正式入口是各版本的`source/streamid/train_distilled.py`；同目录保留的旧stage脚本不是本次运行入口。自带vendor的许可证和本地适配patch一并保留。

## 推荐阅读顺序

1. [架构与训练/推理数据流](ARCHITECTURE_ZH.md)。
2. [基线总入口](baseline/source/streamid/model.py)、[对象与membership](baseline/source/streamid/objects.py)、[MOTIP身份与历史](baseline/source/streamid/identity.py)。
3. [OME核心](ome_update/source/streamid/ome.py)、[OME总入口](ome_update/source/streamid/model.py)、[OME训练接入](ome_update/source/streamid/training.py)。
4. [两版核心文件差异](BASELINE_TO_OME.patch)、[文件差异清单](DIFF_INDEX.json)。
5. [正式评测协议](EVALUATION_ZH.md)、[审阅问题](REVIEW_GUIDE_ZH.md)。

## 状态与证据边界

- 两组原正式训练均因磁盘满导致checkpoint保存失败；已分别从基线3129步、更新版1250步续训，作业89301/89302，总预算各4172更新不变，8卡完整模型/优化器/RNG恢复。
- 已独立提交1860窗口正式评测89307/89308，依赖相应续训成功结束。本页不是实时作业监控，不声称最终完成或公布未验收指标。
- 内部1625窗口验证与正式1860窗口All6评测是不同口径，不能直接横向比较。
- OME更新版8卡短测已通过。上传的`verification`是当时CPU/短测证据，不是最终泛化效果。
- checkpoint现为“新完整断点原子提交后删除旧版本”，持久只保留最新一份。恢复日志会归档回滚步数后的旧JSONL，并通过TensorBoard SessionLog.START剔除重放区间。

## 快照范围

包含两套源码（含自带vendor实现）、配置、运行脚本、CPU验证及正式评测适配；不包含数据集、模型权重、优化器、训练图片、个人认证或完整运行日志。`runtime.py`与数据路径保留服务器绝对路径，这是研究审阅快照，不是跨机器开箱即用安装包。

上传日期：2026-12-04，北京时间。`SOURCE_PROVENANCE.json`记录原始文件来源和SHA256，`PUBLICATION_MANIFEST.json`记录每个文件的字节身份。基线与更新版的snapshot代码可直接按目录对照。
