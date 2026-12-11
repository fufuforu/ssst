# 原始 P 系列源码核查与工程修复

核查对象：`persistent_object_state_update_20261210_v1`，GitHub 原始快照 `2d5bf8cfb083829d2948ad28c38e5ba65fd45cbf`。修改全部位于新的 v2 目录。下列原始行号对应旧快照，不对应 v2。

| 核查项 | 原始源码证据与结论 | v2 处理 |
|---|---|---|
| 历史与当前重复 | `objects.py:137–151` 拼接历史与全部当前 Query；已匹配当前 Query 没有移除，NMS 后仍可能保留 | P1a 联合解码后统一 ID/Mask 竞争；P1b 观测独立解码，关联观测只进入融合，不作为独立最终实例输出 |
| 监督换目标 | `objects.py:141` 将 Superpoint 的 `query_indices` 改到历史槽；`losses.py:45` 沿该映射分配当前 GT，没有历史 GT 身份约束 | 不移动当前支持标签；Loss 专用 ledger 首次绑定预测状态与 GT，之后不因预测匹配改变；可见历史按原身份监督 |
| 同 ID 多次更新 | `model.py:53–63,85–88` 与 `ugo_model.py:41–55` 允许历史槽、预匹配当前槽及普通 ID 分配三条路径重用 ID；`commit` 无同帧检查 | 一个 namespace 内竞争，最终提交集合强制唯一；Memory 拒绝重复 `(ID,time)` 写入 |
| 匈牙利推理 | `persistent_state.py:158–168` 用 `linear_sum_assignment`，先优化全部 cost 再事后过滤 accepted，非法边也影响最优分配 | 正式路由使用 Explicit ID top-1、NEW gate 与候选竞争；新持久状态模块不导入 SciPy。兼容 helper 是预先屏蔽非法边的分数竞争，不被正式路径调用 |
| accepted 维度错误 | `objects.py:119` 为 `[Q,1]`，helper 要求 `[Q,S]`；P1 在多个状态时必然失败。P2 的 `|=` 也不能依靠广播把原位目标扩为 `[Q,S]` | 删除该预匹配路径；新路由显式使用 `[observations,history words]`，空历史与空候选单独覆盖 |
| 分配置信度错位 | `objects.py:125` 对所有旧 ID 取最大概率，未取实际匹配 ID 概率；预匹配还用了初始化而非解码后的 Query | 解码后的 Observation 通过冻结 Explicit ID 关联；使用实际获选 word 对应的 joint score，P2 仅软加权 |
| 不可见历史误罚 | 未被转移正标签的历史槽落入 `losses.py:51` no-object negatives；P2 updater 即使无当前支持仍有非零倍率 | 不可见或未绑定历史不进入 no-object/Mask Loss；无当前有效观测时保持原向量、类别、中心、last_seen，不提交 |
| 训练/推理漂移 | `append_predicted` 与 `Model.step` 分别实现筛选和 ID 更新；训练只在前缀构造历史，无法保证两份代码一直一致 | 新变体统一调用 `GuidedModel.transition`；底层旧入口对持久状态 fail-fast；门禁比较两个入口产生的状态与 scene channels |
| 冻结后有效监督 | 原有新增模块只有被历史预匹配覆盖的路径得到梯度；错误槽位会误监督，首帧新 Query 没有 updater 路径；不能从四个局部单测推导训练有效 | 共享 updater 用于当前观测残差和持久读出；分类、BCE/Dice、ID 沿冻结 heads 传回新增模块。真实 GPU 门禁分别计算各监督项梯度，而非只检查 total |
| 状态尺度与分类先验 | 原 `commit` 再做归一化 EMA，改变冻结分类/ID head 的输入尺度；历史类别概率对 logits 做固定 50% 混合 | 状态直接存储已更新 Query；去掉额外归一化与硬类别混合，类别由当前持久读出预测 |
| 检查点与评测 | 原评测 CLI 的 `--step` 只改报告标签，不加载训练权重；roundtrip 只比较字典，没有真正替换模型继续推理 | CLI 明确加载 checkpoint、核对 step/variant/frozen hash；门禁恢复到新 updater/optimizer 并比较两帧 RGB 输出 |

## 已完成与尚未完成

针对性 CPU 测试覆盖真实小尺寸解码器和 Loss 的四组集成、标签绑定、重新发现、padding 不变性、P0 数值一致性、P2 无先验与配对 P1 一致、投影关闭/打乱及唯一提交。它们使用结构测试数据和模拟光栅化，不替代真实 StreamVGGT、预编译 Renderer 与 GPU 前反向。

旧作业的本次一次性只读核对结果：90530 为 CANCELLED，90532 为 FAILED；90532 的日志仍是缺 NumPy。此前交接中对 90530 的 FAILED 描述不等于当前 Slurm 记录。新任务不重提旧作业，不覆盖其文件。

v2 的 GPU 通过与否以 `gates/*_GPU_GATE.json` 的成功收据为准；短训与 holdout 以各自 COMPLETE/评测文件为准。提交状态不代表门禁通过。
