# P 系列：持久化物体状态更新（代码审阅快照）

2026-12-10 从服务器独立项目复制的 P0/P1/P2/P3 原型，供网页端 GPT 审阅。原始源码逐字节保留；本次发布不修改算法、不修复门禁、不提交训练作业。

## 阅读顺序

1. [协议与源码核查](PERSISTENT_OBJECT_STATE_PROTOCOL_ZH.md)、[交接文档](SERVER_CODEX_HANDOFF_ZH.md)。
2. [实验清单](PERSISTENT_OBJECT_STATE_MANIFEST.json)、[窗口计划](PLAN.json)。
3. [状态模块](persistent_state.py)、[Object Decoder 接入](source/streamid/objects.py)、[模型状态生命周期](source/streamid/model.py)、[流式入口](ugo_model.py)、[加载与冻结](common.py)。
4. [GPU 门禁](persistent_gpu_gate.py)、[训练](persistent_train.py)、[评测](persistent_evaluate.py)、[单元测试](tests/test_persistent_state.py)。

## 组别

- P0：冻结逐帧 Query / Explicit ID 基线。
- P1：持久 Query，由当前观测更新。
- P2：P1 + 历史 Gaussian 投影软可靠性。
- P3：P2 + 可修正、至多 50% 的历史 Membership 融合。

P1/P2/P3 仅允许训练 `objects.persistent_state.*`，其他参数冻结。GT 只用于监督和事后指标；正式状态路由只能使用因果 RGB 与模型预测。

## 验证边界与已知问题

这是原型源码快照，不是已证明有效的训练结果。发布时语法、JSON 解析及 4 个 CPU 单元测试通过；本次未查询或等待 GPU 作业。[本次检查记录](PUBLICATION_CHECKS.json)

交接文档记录作业 90530 在导入阶段因缺 NumPy 失败。快照内 `POSU_GATE.sbatch` 仍直接调用系统 Python，此故障保留供审阅；正确环境入口应为 `python3 "$ROOT/runtime.py" -- "$ROOT/persistent_gpu_gate.py" ...`。

原始清单另记录 90532 提交时为 PENDING，与交接文档时间线不一致；两份文件均原样保留，不能据此判断当前作业状态或门禁通过。源码中的 `CPU_VALIDATION.json` 等历史收据也不代表本次完整 P 系列 GPU 验证。

## 给网页端 GPT 的审阅任务

请基于源码逐项审阅，给出文件、行号、触发条件及最小修复建议，并区分协议意图与实际实现：

1. 持久 Query 与动态 Superpoint 槽位、`query_centers` / `query_indices` 是否一致。
2. 一对一匹配、稳定 ID 复用、NEW 分配、类别先验、不可见状态保持及 reset 生命周期是否正确。
3. updater 梯度是否真正进入训练目标，是否只更新新增模块，checkpoint 是否可恢复与重现。
4. P2 历史投影是否只用过去帧和预测相机；可靠性形状、归一化及错配处理是否正确。
5. P3 Membership 在 Query / Token / Gaussian 维度间是否一致，是否可修正且不压制新物体。
6. 门禁是否充分覆盖完整加载、3 次有效更新、冻结哈希、checkpoint roundtrip 和两帧 RGB 自由推理。
7. 48 窗目的性验证、12 窗独立 holdout、多帧因果评测及空间/Membership 打乱对照是否实际实现。

## 发布范围与运行依赖

包含项目 Python 源码、评测辅助代码、单元测试、协议和第三方许可证。顶层及 `source/streamid/` 中的 `persistent_state.py` 均保留，便于核查导入和副本一致性。

权重（包括 `reference/B0c.pt`）、数据、环境、缓存、checkpoint、逐窗输出和日志留在服务器；`common.py`、`runtime.py` 和数据协议含服务器绝对路径，因此仓库副本不是开箱即用的独立运行环境。`EXPERIMENT.json` 中 U 系列 GitHub 路径是继承元数据，本快照实际发布位置以本目录为准。未包含 `baseline/`。

[源文件 SHA-256 清单](PUBLICATION_SOURCE_MANIFEST.json) 可核对本快照与服务器源码。
