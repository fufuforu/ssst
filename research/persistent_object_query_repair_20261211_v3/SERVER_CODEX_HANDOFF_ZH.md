# v3 修复验证交接

本目录 `/space/mawb/persistent_object_query_repair_20261211_v3` 为本轮唯一活动代码。父目录是 `/space/mawb/persistent_object_query_supervision_20261211_retry1`，不得覆盖。父版门禁通过且四组 500 步短训完成，但 mIoU/T-mIoU 未优于 P0；诊断报告在父版 `diagnosis_20261211_v1/DIAGNOSIS_ZH.md`。

修复设计和约束见本目录 `README.md`。基线结果复用来源见 `P0_REUSE.json`。本版只读使用原始 89557/B0c/LPIPS 权重，没有复制 checkpoint；没有继承父版已训 updater。

提交与状态须读取本版 `SUBMITTED.json`、`SHORT_TRAIN_SUBMITTED.json`，不要使用父版作业号。`CODE_SNAPSHOT.json` 与 `SHORT_TRAIN_SNAPSHOT.json` 在提交前生成，执行中不得修改封存源码。GPU 门禁会写 `gates/*_GPU_GATE.json` 以及整体收据，只有实际通过才允许自动短训。

下一次用户要求检查时，核实 GPU 真实结果；失败先诊断并保留本次产物，不直接重训。完成后按相同口径比较 P0、retry1、本版的 final_scene/all_target6、逐阶段召回和类别正确率。CPU 测试不代表 GPU/效果通过。提交后停止轮询。

本次提交：gate90746（单卡，接收时 Priority 排队、未分配节点）；P1a90747、P1b90748 等门禁；P2a90749 等 P1a，P2b90750 等 P1b；CPU 汇总90751 等两组 P2。已完成一次接收检查并停止轮询。不能将 SUBMITTED/PENDING 视为 GPU 门禁通过。
