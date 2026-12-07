# Stage I 交接（2026-12-05 14:35，Asia/Shanghai）

实验已实现、CPU验证通过并提交；尚未取得GPU结果。不要把Slurm接收等同GPU验证。

- 本地commit：cbb2c8e41ae3abf80728bcc50a844565daa3c17c；未远程推送。
- 89462：collect，单节点8×3090；先原生产代码对照GPU smoke，再补采512记录。提交核对为PENDING，尚无分配节点。
- 89463：analyze，CPU4核/24G；afterok:89462，PENDING Dependency。
- 89464：internal，单节点8×3090；afterok:89463，PENDING Dependency；运行五组128窗口完整自由推理，最后生成报告。
- 正式1860未提交。本轮用户确认“没有 [独立内部验证集]，你看着来吧，反正也不是正式评测，我们只是为了诊断”。现有native-val与正式集图像/场景重叠必须保留披露。

现有记录实测：1041可靠Query，其中700有可靠正确历史候选，696个原Top1正确（99.43%）；冲突子集117/117，其中胜者99、败者18。214个此前可见但无可靠预测ID，127个此前未见。27/700被原gate判NEW。不能从这些数字宣称已验证几何收益。

读取README、CPU_VALIDATION、DIAGNOSTIC_VALIDATION、CHECKPOINT_SCHEMA、EXISTING_RECORD_AUDIT。原checkpoint只读；仅副本model.py接入几何，无OME、无训练，阈值固定0.18864953517913818。

已完成一次有界squeue核对，已停止轮询。用户通知完成后再检查上述三个原作业、FAILED日志与完成收据，不重复提交。若工程故障则先修复明确错误再安排必要重跑，不放宽固定历史gate及上游/RGB位相等断言来掩盖问题。完整阶段完成时核查512覆盖、参数锁只用calibration256、G0-G4内部128覆盖以及逐窗口不变性。分析OFFLINE_RESULTS/INTERNAL_RESULTS/figures，按证据回答六个研究问题；正式1860与可训练模块建议仍未完成。

耗时参考：此前同512窗口采集在8×3090约202秒/最慢rank，不含加载。此次另有每rank7组smoke、CPU参数分析、内部640个策略-窗口和额外渲染，不能沿用原202秒作为本次承诺；排队时间未知。

## 2026-12-05 15:08 检查更新

89462/89463/89464已全部COMPLETED、ExitCode0（节点3dimage-13），无新GPU作业。512记录和128内部窗口覆盖已逐条核查，独立CPU重算G0分配、内部汇总、参数锁选择及上游/RGB哈希全部通过，见run/REVIEW_VERIFICATION.json。代码封存哈希保持一致。

主结论：训练集Center最终分配+5全部来自冲突；Overlap修正9、破坏1（净+8），其中仅1个来自Top1重排。128内部验证五组均Existing151/157、错误NEW5、碎片化10/277；Center极小T-mIoU增益仅3窗口，Overlap总体下降。G1/G2和G3/G4分别逐窗口ID及指标相同。暂无稳定收益，不建议直接实现可训练几何模块。正式1860未执行。

新核查报告run/REVIEWED_RESULTS.md，另有run/CONFLICT_DAMAGE_CASE.json、run/figures/G3_conflict_damage_5076_30.png。原报告和原测量均保留。

重要限制：原内部性能对比无效，G0每个新clip先执行，SAM proposals的16项RGB LRU跨reset保留，后续组重复RGB命中缓存；不能根据6.53秒vs2.48秒或峰值差宣称加速/节省显存。两帧几何张量均值84256字节（82.28KiB）可报告；公平额外延迟/显存仍需专门小规模重测，未提交。

补充：窗口5076原q30被几何变为NEW，但新赢家q5同样可靠匹配GT3；这是同GT重复Query间赢家切换，不得将此例误报为不同GT抢ID或对象整体跟踪恶化。高λ的错误Top1另有4个已记录案例。
