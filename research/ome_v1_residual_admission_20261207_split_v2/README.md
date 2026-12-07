# OME V1：A6000长序列 + 17节点8×4090短窗口

用户要求利用17节点8张4090加速，实验拆分并行。原89571长序列已实测峰值28.459GiB，超过24GB 4090，因此长序列改用16节点4×A6000；原1860短窗口的全部五类对照用8×4090。组内硬件一致，禁止把跨套数据的时间/显存作直接比较。

核心source逐字节等于原V1，权重仍是89557 step4172，没有重训或算法变更。experiment.py只增加suite选择、已完成逐例恢复/预算恢复、独立门禁路径与硬件元数据。每例都独立reset/seed，恢复从完整例开始；已完成例原样hash复制，不重复计算。正在进行但未落盘的一例从头执行，不恢复其临时GPU状态。MIGRATION_VALIDATION.json验证已完成例不被覆盖、预算重放恢复、元数据不符拒绝。

原作业89571取消后，通过migration/COMPLETED_CASES.json逐文件校验迁移。旧目录源/结果保留。两套正式执行前各自重做GPU门禁，分别写run/gates/long和run/gates/short。4090新门禁未完成前不声称已验证。新作业号与单次接收状态见SUBMISSION.json。

入口：long.sbatch（16节点4×A6000），short.sbatch（17节点8×4090），summary.sbatch（afterok依赖两个作业，verify_completion.py逐rank核实后自动汇总）。预设12×13长序列组、1860×5短窗口组、相机/阈值/指标/保护规则与V1完全一致。GPU工程错误停止；容量失败显式报告。

最终产物：run/COMPLETE.json、SUMMARY.json、RESULTS_ZH.md、quality_memory.png、memory_growth.png。正式结果尚未完成时不以提交/门禁替代可行性证据。

完整原协议见PROTOCOL_ZH.md；其中旧单作业资源描述为历史，执行资源以本README与SUBMISSION.json为准。所有主动写入含环境缓存仍限于/space/mawb。GitHub同分支research/ome-v1-residual-admission-20261207，本次快照目录research/ome_v1_residual_admission_20261207_split_v2。
