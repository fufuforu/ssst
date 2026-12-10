# 持久化物体状态更新：服务器 Codex 交接

更新时间：2026-12-10（Asia/Shanghai）  
远程项目目录：`/space/mawb/persistent_object_state_update_20261210_v1`

## 交接目的

请从当前独立 POSU 分支继续，先修复并完成 P1/P2/P3 GPU 门禁，再决定是否启动短程训练。不要从头重新创建分支，不要复制或覆盖已有模型权重，不要因门禁作业失败而重跑 U/R 既有实验。

## 当前调度状态

- U2 短训作业 90501：`COMPLETED`，3dimage-20 单张 A6000，500 步和 step 100/300/500 评测完成。它已不占 GPU。
- POSU 作业 90523：已取消，曾绑定 3dimage-20。
- POSU 作业 90530：Slurm 最终 `FAILED`，节点为 3dimage-11。P1/P2/P3 均在 Python 导入阶段失败，没有执行模型加载、GPU 前反向或门禁。
- 90530 的错误是 `ModuleNotFoundError: No module named 'numpy'`。`POSU_GATE.sbatch` 直接调用系统 `python3 persistent_gpu_gate.py`，而该节点系统 Python 没有实验依赖。必须通过项目 `runtime.py` 启动冻结实验环境，例如：

  ```bash
  python3 "$ROOT/runtime.py" -- "$ROOT/persistent_gpu_gate.py" --branch "$ROOT" --variant P1
  ```

- 90530 未留下任何 `P*_GPU_GATE.json` 成功收据；不能把它当成方法或门禁结果。
- 当前没有正在运行的 POSU 门禁或 POSU 短训作业。重提前先核对 `squeue/sacct`，避免重复作业。

## 已完成的工作

1. 核对了基线、Explicit ID、U 系列、OME、Gaussian 元数据和历史渲染的数据流，结论和协议见 `PERSISTENT_OBJECT_STATE_PROTOCOL_ZH.md`。
2. 在独立目录实现 P0/P1/P2/P3 原型、`persistent_gpu_gate.py`、`persistent_train.py`、`persistent_evaluate.py` 和单元测试。P1/P2/P3 只训练 `objects.persistent_state.*`，其他模型参数保持冻结。
3. CPU/语法检查通过，4 个单元测试通过，覆盖一对一状态匹配、不可见状态保留、Membership 可修正和 updater 梯度。
4. 90530 的失败是环境入口问题：日志 `/space/mawb/persistent_object_state_update_20261210_v1/runtime/job_90530/logs/P1.log`、`P2.log`、`P3.log` 均为缺 NumPy。

## 研究代码核查结论

- 当前 Object Decoder 每帧仍从当前 Superpoint 重新初始化 Query。
- `ObjectMemory` 保存历史 Query 特征、ID、时间、类别投票和置信度，主要用于后置 Explicit ID 关联。
- `scene_records` 保存历史 Spatial/Color Token、Gaussian 元数据和 Membership。
- OME 根据当前预测 ID 通道更新同 ID 的新旧 Token，并刷新被修改 Token 的 Gaussian 元数据；历史 Membership channel 会保留原值，不会全量重新预测。
- U1/U2/U3 在当前 Query 生成之后利用历史状态做 refinement、Membership completion 或生成候选，未改变逐帧重新初始化的范式。
- P2 用预测相机下的历史 Gaussian 回渲 Mask、深度、alpha、RGB 误差和当前预测 confidence 形成软可靠性，不使用 GT 相机、Mask、ID 做推理路由。
- P3 对可靠历史 Membership 做限幅软融合，保留至少一半当前预测以便纠错。此设计尚未经 GPU 验证。

## 需要服务器 Codex 继续的步骤

1. 阅读 `/space/mawb/AGENTS.md`，特别是“提交后停止轮询”规则；读本交接文档、`PERSISTENT_OBJECT_STATE_PROTOCOL_ZH.md`、`PERSISTENT_OBJECT_STATE_MANIFEST.json`。
2. 修复 `POSU_GATE.sbatch`：P1/P2/P3 三次调用全部改用 `runtime.py -- <script>` 启动；保留离线环境、缓存/TMP 路径均位于 `/space/mawb` 的约束。
3. 提交前用项目 runtime 在 CPU 上跑语法和 4 个单元测试；对 GPU 脚本做 `--help`/导入检查。核实 90530 的 FAILED 状态后，提交一份允许 `3090,4090,a6000` 任意节点、单 GPU、24 GiB 的新门禁脚本，保留用户要求的“任一节点有空卡即可运行”行为。
4. 门禁依次对 P1/P2/P3 各做 3 个有效更新；检查有限非零梯度、只更新新增 updater、原参数冻结哈希不变、checkpoint roundtrip 和两帧 RGB-only 自由推理。脚本写每组独立 JSON 收据，并记录实际 GPU 型号、显存和退出状态。
5. 只按项目规则做一次提交接收核对后停止轮询。等用户通知完成再查门禁结果；门禁完成前不启动 500 步训练。
6. 若门禁通过，先审阅并修正任何 P1/P2/P3 实际代码问题，再按相同训练预算运行 step 0/100/300/500；P0 基线、48 个 Stage A 目的性验证窗口和 12 个独立 holdout 协议沿用 `PLAN.json`。持久化状态主张必须加入 P2 空间映射打乱对照；P3 Membership 必须加入关闭/打乱对照。GT 只能用于监督和事后分数。

## 注意事项和当前未知项

- 90530 没有进入模型代码，因此当前单元测试只能证明纯状态模块的局部逻辑，不能证明 P1/P2/P3 已能完整加载、运行或训练。
- 需要重点审阅 `source/streamid/objects.py` 中持久查询与 Superpoint Query 的槽位对应、`query_centers` 与 `query_indices` 映射、稳定 ID 复用、历史类别先验，以及 Membership 的 Gaussian/Token 维度关系。
- 多帧评测应按 RGB 时间顺序逐帧调用 `model.step`，不得用未来帧、GT 相机、GT ID 或 GT Mask 建立持久状态。
- U2 的正向有效性尚未证明：它的 48 窗口无历史 step 500 对照优于有历史结果。该结果提示持久状态必须与旧 U2 后处理分开评价。
- U/R 与 POSU 是不同实验；不要把 R2 的训练失败/负结果或 U2 的指标当成 POSU 的对照结果，除非确认同窗口和同协议可比。

## 关键文件

- 协议和源码核查：`PERSISTENT_OBJECT_STATE_PROTOCOL_ZH.md`
- 实验计划：`PLAN.json`
- 实验清单：`PERSISTENT_OBJECT_STATE_MANIFEST.json`
- 门禁：`POSU_GATE.sbatch`、`persistent_gpu_gate.py`
- 训练：`persistent_train.py`
- 评测：`persistent_evaluate.py`
- 新状态模块：`persistent_state.py`、`source/streamid/persistent_state.py`
- 当前独立状态/query 接入：`source/streamid/model.py`、`source/streamid/objects.py`、`ugo_model.py`、`common.py`
- 单元测试：`tests/test_persistent_state.py`
- 失败作业日志：`runtime/job_90530/logs/`
