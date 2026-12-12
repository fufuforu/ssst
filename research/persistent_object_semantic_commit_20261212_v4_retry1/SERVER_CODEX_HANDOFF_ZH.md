# v4 retry1 接手

活动目录 `/space/mawb/persistent_object_semantic_commit_20261212_v4_retry1`。父版90788在100步验证时被唯一ID断言阻止，checkpoint和100步训练日志有效。故障见reference/PREVIOUS_FAILURE.json，修复原理及研究边界见README.md。

本版只修复去重后重组装产生的新候选未参与ID竞争的边界；网络、Loss及v4语义监督保持不变。禁止从零重训，恢复点见RESUME_PROVENANCE.json，总预算仍500步。新门禁包含fresh三步检查和保存的step100 checkpoint在48窗口上的完整验证。通过后仅恢复一个P1b的101–500步，CPU汇总等待其成功。

作业见SUBMITTED.json、SHORT_TRAIN_SUBMITTED.json；接收状态不是GPU成功。重启/检查前先读实际收据。若再失败保留产物先定位，不重复训练。已提交后停止轮询。

作业90791：新门禁+step100完整验证，接收时RUNNING/3dimage-17/单4090。90792：依赖90791成功后从100恢复。90793：CPU汇总等待90792。旧90789已取消（从未运行）。已完成一次接收核对，停止轮询。

2026-12-12最新审查：90791及step100的48窗口验证已通过。100步相对初始化mIoU/T-mIoU均回退，按读取分数前固定的预算门限，90792和90793在未运行时取消；没有继续101–500步。检查记录在 `/space/mawb/persistent_object_maintenance_20261212_v1`。90794只做56帧StageA工程审计，绝不自动恢复训练。原step100恢复点保留。
