# v4 单组对照交接

活动目录 `/space/mawb/persistent_object_semantic_commit_20261211_v4`。本轮只允许P1b一个500步短训，不自动扩展四组。设计、差异和局限见README.md。父版诊断90782证据见reference/DIAGNOSIS_JOB90782_ZH.md，父版完整结果见reference/V3_RESULTS.json。

新门禁和短训均使用本目录封存源码，不能复用父版GPU门禁。训练从原始初始化开始，旧已训权重仅作对照。P0与P1b初始化评测按SHA复用，GPU门禁核对初始化digest。不得把缓存分数当作新模型效果。

读取SUBMITTED.json和SHORT_TRAIN_SUBMITTED.json取得实际作业与一次接收状态。成功门禁后自动进入P1b500步，再汇总。收到用户检查请求时再核对进展；提交后停止轮询。失败保留产物，不直接重训。完成后报告相对P0、v3P1b和自身初始化的变化。

本次作业：门禁90787，接收时RUNNING/3dimage-11/单GPU；P1b短训90788等待门禁成功，CPU汇总90789等待短训。已完成一次接收检查并停止轮询；RUNNING不代表门禁已通过。
