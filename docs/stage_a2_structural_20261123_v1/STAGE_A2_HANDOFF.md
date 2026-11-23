# Stage A2 交接

分支 `research/stage-a2-structural-20261123`；代码 `stagea2/`；运行根 `experiments/stage_a2_structural_20261123_v1`；本目录六份文档为当前CPU证据。不要与Stage A全局A2预算组混淆。

## 数据与复现

源Stage A：`experiments/stage_a_20261123_v1/local_counterfactual_v3_stable_alpha`，只读。B1 checkpoint：`experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/train/checkpoint_final_live.pt`；SHA256 `f9c83556bf9e8e33c832b79b2efeba6e942dd4fda8f3807861464a3bb0bf4f89`。CPU复用未重新读取大模型checkpoint；源文件逐项hash在PROVENANCE.json，GPU启动重新验证checkpoint及Stage A封存源码清单。

Python `/space/mawb/anaconda3/envs/tokengs/bin/python`。CPU命令：`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .../python -m stagea2.analyze --source experiments/stage_a_20261123_v1/local_counterfactual_v3_stable_alpha --out <新的独立空目录>`。程序拒绝覆盖；匹配敏感性 `python -m stagea2.sensitivity --out <CPU输出目录>`。文档 `python -m stagea2.write_documents` 只生成当前CPU文档，GPU后需据实更新。

关键文件：CANDIDATES_112.csv（含跳过原因）、TOKEN_METRICS_AND_GAINS_62.csv、INITIALIZATION_AND_UTILIZATION.csv、SUMMARY.json、PRIMARY_CONDITIONAL.json、EXPLORATORY_CONDITIONAL.json、MATCHING[_SENSITIVITY].json、LOSO_PROBES.json、PROVENANCE.json及全部PNG。CSV/JSON与原始图保存在独立实验目录（gitignore），文档目录附轻量统计快照；不可用缺失GPU结果替代它们。

## GPU任务

`controls_v1/run_config.json`为8个按特征选定Token、checkpoint和隔离策略；`source/`快照、SOURCE_SHA256SUMS、CHECKPOINT_SHA256、run.sbatch可复现。新任务读取旧模型封存快照，不导入当前工作区的既有未提交模型修改。具体作业号/状态以SUBMITTED.json为准，若尚不存在则未提交，不猜测。

任务：1GPU，8CPU，96GB，8小时上限，排除3dimage-12/13；16窗只读几何前向捕获，8Token×9控制×P0/16/64步，完成后同进程汇总，不额外提交重复报告任务。输出DENSE_EVIDENCE.pt、DENSE_METRICS_112.csv、CONTROL_RESULTS.csv、每臂轨迹/参数/图像/贡献、GPU_COMPLETE.json及CONTROL_SUMMARY.json。只有GPU_COMPLETE=PASSED才能称新实验完成。RUNNING不等于前后向已验证。

遵守 `/space/mawb/AGENTS.md`：提交后一次有界状态核对即停止；用户通知完成后再检查。不要持续监控，不修改87011/87015，不重新提交仍在运行或已有STARTED的任务。故障应保留部分日志，修复后创建controls_v2等新目录，不能覆盖。

## 后续验收

先检查源码hash/模型状态一致性、64GS P0回放、非有限梯度门禁、Context与Novel分离、9组参数数量及共享条件恒等性；再看匹配四臂/重布置的房间CI、16/64步敏感性与新GS贡献。核对稠密预测/Oracle是否比稀疏代理可靠；稠密采样法向仍不是mesh真值。分离低可见性候选、不能把空mask收益当零。

只有测量/机制结果相容后才扩展独立房间或受控渲染。当前六份文档明示未完成项目，不能宣布整个Stage A2任务的科学验证已完成。

## 本次提交收据

```json
{
  "time": "2026-11-23T23:24:27.105830+08:00",
  "job": "87283",
  "resources": {
    "gpus": 1,
    "cpus": 8,
    "memory": "96G",
    "time_limit": "08:00:00",
    "exclude": [
      "3dimage-12",
      "3dimage-13"
    ]
  },
  "status": "ACCEPTED_GPU_UNVERIFIED",
  "source_commit": "fc89351",
  "polling_stopped": true,
  "global_jobs_modified": false,
  "dependency": "Single job: dense16 capture -> eight-token controls -> CPU summaries; no separate evaluation job",
  "single_scheduler_check": [
    "87283|StageA2_structure_controls|PENDING|3090,4090,a6000||gres/gpu:1|(None)"
  ]
}
```

4项CPU测试通过。GPU前向/反向/首步尚未核实；已停止轮询，等用户通知完成后再检查。Git提交fc89351已创建；仓库自动gc随后报告历史对象缺失（bc61229d…），未尝试修复共享仓库。源码快照和SHA清单另行完整保存。
