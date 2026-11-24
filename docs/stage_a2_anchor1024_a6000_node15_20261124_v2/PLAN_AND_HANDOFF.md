# 1024维anchor读取组：15节点四卡A6000恢复

用户授权改用A6000，并指出15节点6卡空闲。提交前Slurm确认该节点共8卡A6000、已分配2卡、未分配6卡；CPU已分配16/128、内存80/500GiB。新链固定3dimage-15，申请4张A6000（不影响已有2卡任务），单进程单卡、梯度累积2次，全局batch仍8。训练与冒烟申请16CPU/192GiB，4epoch/4172次Adam更新；没有改用6卡而改变batch/样本权重。

旧87350在3090首前向OOM，尚未完成一次优化更新；旧87351–87354已取消。旧目录/日志/模型快照完整保留。新独立根为experiments/stage_a2_anchor1024_a6000_node15_20261124_v2，不读取旧失败尝试的临时权重。1024维query/semantic/mask、anchor内容注意力、关闭query图像CA、4096×16=65536GS、原从头初始化、优化/损失/数据/相机/冻结与梯度隔离策略均保持。wide.py逐字哈希及构造/初始化/理解契约函数AST与旧版本相同。

## 4卡适配及实际验证

使用原已验证生产脚本scripts/factorial_accumulation.py：rank r先处理order[step*8+r]、再处理order[step*8+4+r]。每个micro loss除2，每次micro都进行DDP同步；仅在累积完成后分别裁剪两分支并进行一次Adam更新。不使用no_sync额外分配梯度缓冲。每次backward后释放本micro的anchor图状态。损失/PSNR等指标为两micro均值；部分几何/分配诊断沿原实现描述最后一个micro，仅作工程诊断。

CPU真实四进程Gloo-DDP测试通过：运行原累积函数，比较3次更新后的双分支参数和全部Adam步数/一二阶矩，与全8样本参考计算在float64下匹配；包含各分支裁剪。全部4epoch/4172个global batch的8个样本及顺序与原8卡完全一致。另验证训练循环、smoke和32步pilot门禁、checkpoint gather、正式完成审计与成本报告改为4rank；4rank完成收据成功、错误8rank声明被拒绝。

3项等价性/循环测试及1项完成审计测试通过，日志见CPU_EQUIVALENCE.log和CPU_RECEIPT_TEST.log。CPU数值等价不代表完整GPU训练bitwise一致，也不证明48GB显存足够；真实前后向、峰值、冻结/隔离、初始化及各rank参数更新仍由GPU门禁核实。

## 执行链

4卡A6000五偏移smoke→同源重新初始化32步pilot及门禁→再次同源初始化正式4172步→4卡A6000导出→1卡A6000正式重建+Context2/Novel4理解评分→CPU汇总。全链固定15节点；报告额外依赖旧共同基线评分87343，未修改基线/256维续训链。

初始源仍为epoch0、空Adam的ZERO任务资产，预适配VGGT/SAM冻结；原生重建2048维、SP初始化256维、理解1024维，未降低分辨率/GS/Token预算或偷换精度来规避OOM。4卡使ZeRO分片/计算时间发生变化，需报告实际显存和耗时，不从CPU测试推断实际训练时长；96h只是训练时限。

B1/configuration.json、CONFIG_DIFF.json记录资源/路径变化，SOURCE_SHA256SUMS封存全部代码脚本，SOURCE_CHECKPOINT_SHA256固定原初始化资产。输出B1/train、B1/siu3r、reports/RESULTS.md和UNDERSTANDING_RESULTS.json，TensorBoard位于B1/tensorboard。旧TensorBoard服务未重启。

遵守/space/mawb/AGENTS.md：提交后只做一次接收核对即停止，不等待首步、冒烟或训练完成。GPU未验证时明确标注，失败保留日志，不覆盖或自动重试。后续用户通知时检查SUBMITTED.json、门禁/训练/导出/评分/汇总收据，沿实际状态继续，不重复提交。

## 实际提交收据（源实现4d2c278）

```json
{
  "time": "2026-11-24T11:35:03.610162+08:00",
  "status": "ACCEPTED_GPU_UNVERIFIED",
  "jobs": {
    "smoke": "87362",
    "train": "87363",
    "export": "87364",
    "score": "87365",
    "report": "87366"
  },
  "node": "3dimage-15",
  "partition": "a6000",
  "training_gpus": 4,
  "accumulation": 2,
  "global_batch": 8,
  "training_epochs": 4,
  "optimizer_updates": 4172,
  "resources": {
    "smoke": "4A6000/192G/2h limit",
    "train": "4A6000/192G/96h limit; includes fresh32-step pilot",
    "export": "4A6000/192G/24h limit",
    "score": "1A6000/64G/24h limit",
    "report": "CPU/64G/2h limit"
  },
  "previous_failure_preserved": true,
  "other_training_jobs_modified": false,
  "polling_stopped": true,
  "single_scheduler_check": [
    "87366|A2wide_A6000_4gpu_v2_report|PENDING|a6000||N/A|(Dependency)",
    "87365|A2wide_A6000_4gpu_v2_score|PENDING|a6000||gres/gpu:1|(Dependency)",
    "87364|A2wide_A6000_4gpu_v2_export|PENDING|a6000||gres/gpu:4|(Dependency)",
    "87363|A2wide_A6000_4gpu_v2_train|PENDING|a6000||gres/gpu:4|(Dependency)",
    "87362|A2wide_A6000_4gpu_v2_smoke|PENDING|a6000||gres/gpu:4|(None)"
  ]
}
```

87362冒烟→87363训练（含32步pilot）→87364导出→87365评分→87366汇总。唯一状态核对时全部PENDING，尚未分配GPU；固定请求3dimage-15。完整GPU前后向、首步、48GB峰值尚未核实。已停止轮询，等用户通知完成后检查，不把PENDING或RUNNING写成门禁通过。
