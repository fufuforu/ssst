# Persistent Object Query 修复验证 v3（2026-12-11）

这是独立的机制修复试验，原始 P 系列、retry1 源码、权重和负结果均保留。当前结果状态以 `SUBMITTED.json`、`SHORT_TRAIN_SUBMITTED.json` 和实际 gate/run/evaluation 收据为准。CPU 测试通过不等于 GPU 门禁通过。

## 修复范围

1. **观测与持久层分开。** 原始冻结 decoder 输出作为 Observation Query；它的 A2 多对一类别/Mask 监督保留。另用原有 updater 产生独立持久读出，唯一实例正负监督只作用于该读出，不再对同一个观测 logits 同时要求真实类别和 No Object。未增加参数。冻结的观测辅助 Loss 是监测/原权重保留项，本身不更新参数；持久分类、Mask、Membership 和 ID Loss 更新 updater。
2. **观测兜底。** b 方案不再因成功预测关联就隐藏所有关联观测。经候选去重的当前读出保留，继承预测 ID，与历史读出在统一 transition 中竞争。同帧每 ID 仍只能提交一次；不同类或不重叠的冲突保留 NEW 恢复机会。GT 不参与正式前向。
3. **当前观测作为历史读出基底。** 可靠同 ID 观测经原有置信度/类别/Mask 一致性筛选后，a 取单个、b 加权聚合。历史 decoded Query 和三维特征修正此读出。不再从旧 token 出发只做很小的残差移动；无当前观测时保留旧状态，且不承担当前 Mask/类别监督。
4. **历史身份不因恢复而成为 No Object。** 更好的当前持久读出赢得恢复监督时，对应旧历史行忽略本次输出监督，保留原绑定。不存在当前有效观测的历史也忽略当前分割监督。
5. **实际关联的梯度归因。** 预测路由继续使用 detached memory。Loss 中将同一预测 ID 的历史特征连接到本 clip 先前实际提交的 token，逐值验证与正式 memory 完全一致，让已有生产关联 Loss 能训练状态生成器。此连接只影响反向传播，不改变前向词表、特征、ID 或标签分配，不增加 Loss。
6. **诊断与报告。** 新增持久读出候选、Mask NMS、ID 竞争、最终提交四阶段召回；标注是否实际测量状态保留。整合已验证的严格 JSON 写入修复，CPU 汇总显式设置工作区缓存路径。

主要入口：`source/streamid/persistent_decoder.py`、`persistent_supervision.py`、`losses.py`、`ugo_model.py`；回归测试 `tests/test_repair.py`。

## 公平对照和执行

- P0 原始行为保留；复用已完成的 job90676 评测，三份原始结果的 SHA 与来源见 `P0_REUSE.json`。P0 源码、评测函数及三份协议已逐字核对一致。复用 P0 没有新 GPU 评测作业。
- 四组仍从 89557 step4172 + B0c 初始化；不加载上一轮 500 步 updater。新增理解模块参数仍为 2,506,753，主干/重建/renderer/原始理解头/ID 头冻结。
- 每组 500 步，原 96 训练窗口；step0/100/300/500 评测 48 StageA 窗口，结束后 12 独立 holdout 和三场景 4/8/16 帧 RGB-only 因果推理。P2 保留同 checkpoint 关闭/打乱先验对照。重建预算、指标定义与原版一致。
- 新版本必须重新通过三步 GPU 门禁，额外检查真实关联 Loss 有非零 updater 梯度。通过后 P1a/P1b 可并行，P2a/P2b 各等待对应 P1 完成，最后 CPU 汇总。依赖只是执行顺序，P2 不继承 P1 训练权重。
- 提交后做一次有界接收核对，然后停止轮询。没有新增长训或八卡训练。

这些改动解决的是已复现的机制问题，不保证性能提升。应同时比较原 P0、retry1 和本版，关注分类/召回能否恢复，不能仅用重复提交为零或 T-SR 上升判定成功。
