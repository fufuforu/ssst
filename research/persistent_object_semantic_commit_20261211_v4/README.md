# P1b 语义监督与唯一提交解耦对照 v4

本轮只运行一个 P1b，验证一项监督改动。父版本为 `/space/mawb/persistent_object_query_repair_20261211_v3`，旧源码、checkpoint 和结果保留。本版本从 89557 step4172 + B0c + fresh updater 初始化，不继承 v3 已训 updater。

## 唯一研究变量

v3 用“是否被历史覆盖/是否赢得唯一目标竞争”决定当前持久读出的类别目标，导致不读取历史覆盖的当前读出收到不同的语义标签。GPU 诊断90782已确认原始观测保持P0表现，而学习后的残差带来额外退化。

本版保持网络、参数、历史读取、推理路由、去重与面积规则不变，只在 `source/streamid/persistent_supervision.py` 中分开两种训练目标：

- 类别与本帧 Mask：每个有SAM支持的当前持久读出保留其A2 GT类别和Mask。被历史覆盖或作为重复候选，不再改变其物体语义。没有支持的当前候选仍是No Object。
- 跨帧身份与Scene/Global Membership：沿用原来的唯一目标，`matched_ids`、`thing_valid`、`rows/cols` 不扩大到多个同GT候选。历史绑定不随当前误匹配更改。

局部类别/Mask按GT分组平均，保留既有Loss权重；没有增加Loss或模块。正式输出仍通过预测ID、NEW、NMS和候选竞争决定提交，不使用GT。每个ID每帧最多提交一次；同一GT是否仍产生多个预测状态需要评测，不能由此约束直接保证。

这是监督职责的单因素对照，不宣称已完整解决新物体聚合和持久层唯一表示，也不承诺会优于P0。网络与路由锁定，历史上下文的修改推迟到有证据需要时。

## 验证协议

只训练原有updater的2,506,753参数，主干/重建/Renderer/原有理解头与ID头冻结。96训练窗口、500更新；48 StageA窗口在0/100/300/500步验证，结束后12独立holdout和原三场景4/8/16帧RGB-only测试。P1a/P2/P3不提交。

P0评测和P1b初始化评测复用逐字一致的既有结果，来源及SHA见 `EVALUATION_REUSE.json`。网络、路由、配置与初始化代码已与v3逐字核对（仅运行根路径改变），GPU门禁会额外核对fresh updater与缓存初始化报告的digest完全一致。缓存不能替代新GPU门禁；新门禁验证三次真实更新、五类梯度、冻结、checkpoint恢复、RGB自由推理和精确一致性，通过后才自动短训。

主要比较：P0、v3 P1b、本版的相同口径mIoU/T-mIoU/T-SR、实际实例召回、NEW、ID错误和同GT状态数量。初始化相同而最终变化不同，才能归因于监督改动。已有小回放结果只用于机制定位，不作为正式提升证据。

## 接手

实际作业号见 `SUBMITTED.json` 和 `SHORT_TRAIN_SUBMITTED.json`。提交后仅一次接收核对，然后停止轮询。CPU测试通过不等于GPU或效果通过。
