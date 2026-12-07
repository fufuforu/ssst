# RIA 中文交接（2026-12-07T14:44:56.836080+08:00）

## 本轮状态

独立实验根`/space/mawb/ria_20261207_retry1`。代码/协议/CPU边界测试/诊断计数样例/89557权重与数据审计/训练评测源一致性已完成；正式作业已经提交。GPU门禁、正式训练和评测尚未核实，不得把接收状态当成功结果。

- train 89604：3dimage-17，8×4090。先8rank真实RGB初始等价门禁，再8rank三步身份训练、冻结不变验证；全部通过才进行四组4172更新。
- evaluate 89605：同节点8×4090，afterok:89604。B0/B0c/B1/B2/B3各1860正式窗口，固定状态与自身闭环分别诊断，另测observer关闭的时延/显存。
- summary 89606：afterok:89605，CPU汇总，调度分配1×4090以满足该分区调度条件（不运行GPU计算）。检查全部覆盖和B0重放，生成SUMMARY、RESULTS_ZH及COMPLETE，准备publication/staging。

单次接收快照：
```
JOBID PARTITION                         NAME    STATE       TIME               NODELIST(REASON)
             89606      4090                  RIA_summary  PENDING       0:00                   (Dependency)
             89605      4090                 RIA_evaluate  PENDING       0:00                   (Dependency)
             89604      4090                    RIA_train  PENDING       0:00                         (None)
```

已停止轮询，等用户下一次通知后检查。依据/space/mawb/AGENTS.md：“提交后只做一次有界状态核对”“不得借此持续等待训练进展”。不创建后台监控，不重复提交，不改已封存运行源码。

## 阅读与研究约束

先读PROTOCOL_ZH.md、REFERENCES_ZH.md、EXPERIMENT.json、SUBMISSION.json及validation收据。原B0是89557 step4172，原89567结果保留在reference/BASELINE_89567.json。B0c是同初始化、同4172更新预算的语义继续训练公平对照；主要比较B1-B0c、B2-B1、B3-B2。

当前RGB局部Query/Membership→身份关联→原冲突分配→原OME更新；历史空间直接来自当前scene_records，不维护第二套历史Token。只训练identity参数，原重建/A2/相机深度/双向OME/GroupEncoder冻结。B1/B2 NEW始终读原始语义统计，B3才显式加入几何；无重叠为证据不足，不直接判新。没有额外Loss、几何监督或GT几何推理。

训练8337窗口、2Context+2Novel、4epoch、全局batch8、seed42。正式1860窗口、2Context+4Novel，沿用89567预测相机与原指标，不做长序列、不用正式集选参数。新空间残差/几何头零初始化，B0c参数schema与原头完全相同。原模型、OME Admission目录与作业均未修改。

## 下次检查

一次核对上述原作业的sacct退出码、logs和FAILED收据。GPU_RUNTIME_rank0..7与GPU_TRAIN_rank0..7、GPU_GATE_COMPLETE必须passed。正式训练查看run/TRAIN_COMPLETE_rank0..7、TRAIN_COMPLETE、四头checkpoint哈希及各rank一致性。训练恢复用RESUME.json指定的两代checkpoint，保留optimizer和各rank RNG，不能从头追加预算。

评测查看evaluation/run/COMPLETE_rank0..7、1860 records/traces与5组2模式预测；所有失败与部分产物保留。不要仅因缺最终文件就重复训练或评测。若存在无对应record的孤立预测，先审核并迁移到独立失败归档，再从该窗口恢复，不静默删。

最终核查SUMMARY/RESULTS_ZH/COMPLETE、B0重放容差，分开看fixed与closed的Existing准确率、NEW P/R、错误新ID、误合并、物体碎片化、冲突来源、几何可用率、observer关闭后的开销和配对scene bootstrap。低可靠历史/未知Query单列；T-SR不是正确跟踪率。单seed和两Context不能推断长序列收益。正负结果都报告。

## GitHub与完整记录

分支research/ria-20261207，目录research/ria_20261207_v1。本机正常Git凭据可推送；服务器无push凭据，禁止复制凭据到服务器。当前代码、协议、验证和提交记录在本次会话用本机同步；作业结果完成后会准备publication/staging，用户下一次检查时审核并同步结果与更新交接，无需重新询问授权。未产生最终结果之前不得声称已发布完整结果。

服务器保留全部代码、文献文本/官方关联源码hash、旧诊断、配置、源封存、checkpoint/optimizer/RNG、训练JSONL、逐窗诊断trace、压缩预测和聚合结果。GitHub仅上传可审核代码/协议/验证/聚合结果，不上传权重、数据、optimizer、环境或大量预测。

S2GS官方仓库当时为空，仅论文可核验；其余四项已读论文和可用官方实现。旧几何center/overlap无稳定泛化收益、旧SAM LRU计时污染和旧NEW阈值不兼容诊断均已归档并在方案中处理。

## 2026-12-07 14:44检查与独立重试

旧89599在GPU runtime门禁失败，正式训练0更新；89600/89601因afterok无法运行，已取消并由新链替代。旧目录、日志、失败收据保留。

遗漏的89567确定性设置已在`/space/mawb/ria_20261207_retry1`补齐：推理确定性算法与cuBLAS workspace；新增B0_REPEAT原模型重复控制，逐位断言不放宽，所有模型源文件与v1逐字节相同。CPU验证与诊断样例重新通过，详见FIX_89599.json和validation/RETRY_SOURCE_PARITY.json。

新作业89604训练/门禁（17节点8×4090）、89605评测afterok:89604、89606汇总afterok:89605。一次接收快照均PENDING；GPU尚未核实。已停止轮询，下次检查只看新作业及新目录。GitHub同分支的research/ria_20261207_v1更新为当前retry1封存快照，服务器v1失败现场原样保留。
