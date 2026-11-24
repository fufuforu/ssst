# 代码、运行与验收

代码 `stagea_refine/`，CPU测试 `tests/test_a2_one_step_refine.py`。独立分支和模型/协议详见PLAN.md。所有新增产物位于 `experiments/a2_understanding_refine_once_20261124_v1`（RUN）；旧A2训练和评测不变。

原模型R0不训练，复用A2 epoch4及87343全量评分；R1/R2分别只训练新增一次refiner，各1epoch。核对时87346 epoch8续训占node12的8卡、87363 1024维新组占node15的4卡，87343评分占node11单卡；新任务交给Slurm分配空闲3090/4090/A6000，不手工占用这些卡或修改既有作业。

Python：`/space/mawb/anaconda3/envs/tokengs/bin/python`。流程：

1. `python -m stagea_refine.prepare`：checkpoint哈希核对，独立冻结代码快照和配置、原官方导出器的单步hook、官方评分、sbatch语法/AST与源码SHA检查。
2. `python -m stagea_refine.submit`：R1/R2各smoke→train→export→score；配对报告依赖两组score及既有87343成功。每组4GPU smoke/训练/导出，1GPU评分；CPU汇总。
3. GPU执行本身尚未验证。提交后一次有界调度核对，保存收据后停止；遵循 `/space/mawb/AGENTS.md`，等用户通知完成再检查。

验收文件：R1/R2 `smoke/COMPLETE.json`须2更新，`P0_BASELINE_REPLAY_rank*.json`须原A2 PNG一致、`UPDATE_AUDIT_rank*.json`包含条件反事实；`refiner_train/COMPLETE.json`须1043更新、4rank/批8/零base更新；`FROZEN_ENDPOINT_rank*.json`须内容/版本相同且无梯度；正式`checkpoint_final.pt`只保存新增模块并引用A2完整哈希，`checkpoint_latest.pt`保存优化器便于工程恢复，但未自动开启续跑。

导出器先严格加载冻结A2，随后附加refiner，再进行所有参数版本守卫；FINAL_CHECKPOINT_FROZEN.json同时记录refiner和frozen A2 SHA。配置中的cumulative_epochs=4仅指冻结base，正式结果额外明确refiner_training_epochs=1，不能说重训A2或完整模型已训练5epoch。

最终 `reports/COMPLETE.json`为THREE_WAY_FORMAL_COMPLETE，报告/原始逐视图CSV/官方理解指标/房间CI均位于reports。端点训练JSONL和TensorBoard分别保留。未完成项不得填写预期指标。

若GPU门禁失败，保留失败目录/日志并诊断；不得绕过P0一致性、冻结或语义有效性检查，也不得直接重训/重提取消的作业。

## 实际提交与一次接收核对

```json
{
  "time": "2026-11-24T14:07:47.060389+08:00",
  "jobs": {
    "R1": {
      "smoke": "87381",
      "train": "87382",
      "export": "87383",
      "score": "87384"
    },
    "R2": {
      "smoke": "87385",
      "train": "87386",
      "export": "87387",
      "score": "87388"
    },
    "report": "87390"
  },
  "status": "SUBMITTED_GPU_UNVERIFIED",
  "single_scheduler_check": [
    "87381|A2Ref_R1_smoke|RUNNING|3090|3dimage-11|gres/gpu:4|3dimage-11",
    "87385|A2Ref_R2_smoke|RUNNING|3090|3dimage-11|gres/gpu:4|3dimage-11",
    "87390|A2Ref_report|PENDING|3090,4090,a6000||N/A|(Dependency)",
    "87388|A2Ref_R2_score|PENDING|3090,4090,a6000||gres/gpu:1|(Dependency)",
    "87387|A2Ref_R2_export|PENDING|3090,4090,a6000||gres/gpu:4|(Dependency)",
    "87386|A2Ref_R2_train|PENDING|3090,4090,a6000||gres/gpu:4|(Dependency)",
    "87384|A2Ref_R1_score|PENDING|3090,4090,a6000||gres/gpu:1|(Dependency)",
    "87383|A2Ref_R1_export|PENDING|3090,4090,a6000||gres/gpu:4|(Dependency)",
    "87382|A2Ref_R1_train|PENDING|3090,4090,a6000||gres/gpu:4|(Dependency)"
  ],
  "resources": "Each arm:4GPU smoke/train/export,1GPU score;3090/4090/A6000; CPU report",
  "base_retrained": false,
  "source_checkpoint_sha256": "2eb83d98a12779bd763a99d632043f92f09c1d79c929cd8ad7211b90aba530fe",
  "base_epoch": 4,
  "refine_steps": 1,
  "refiner_epochs": 1,
  "refiner_parameters_per_arm": 66215,
  "baseline_score_verified_complete": true,
  "baseline_novel_psnr": 24.445649279573914,
  "baseline_dependency_repair": "First report submission rejected dependency on historical87343; successful complete receipts checked and report depends only on new scores; no duplicate train/eval submission",
  "worker_source_seal_unchanged": true,
  "old_jobs_modified": false,
  "polling_stopped": true
}
```

GPU首步/反向尚未验证；提交中仅修复汇总对已完成历史作业号的依赖，原封存worker代码未更改。已停止轮询，等用户通知完成后再检查。

## 完成核查

两组训练、导出、评分、87390汇总全部成功，四卡1043更新、A2冻结、refiner最终文件SHA与正式评分一致。详见RESULTS_VERIFIED.md和verified_results/。R1/R2结果是Novel4，尚未评分其Target6理解，不混用口径。未新增提交。
