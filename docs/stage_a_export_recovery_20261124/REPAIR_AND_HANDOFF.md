# Stage A 导出错误修复与评测恢复

修复问题：导出器在构造模型时调用native_options(cfg)，但同一函数内的import位于构造调用之后，Python因此将其当成未赋值局部变量。修复只移动import到构造之前；模型预算、安装逻辑、checkpoint加载与渲染/评分协议均保持。生成器sprecon.budget_variant.exporter和stagea.prepare也同时修复，避免未来新实验继续生成故障代码。

2项CPU回归测试通过：执行实际main构造部分，原A1/A2均复现UnboundLocalError，修复后验证2048×32、4096×16参数与先构造后安装顺序；未来生成器也通过。AST验证除import顺序外导出函数语句不变；budget/native_options/install三个运行函数未变。未把CPU构造测试当作GPU前向验证。

恢复目录：experiments/stage_a_export_recovery_20261124_v1/A1及A2。原Stage A封存源码、旧失败导出与日志保留，未修改。新B1/train和model_code链接到原训练及模型快照，导出只读；checkpoint逐文件SHA已计算，并在GPU导出启动重新校验。8 rank训练、冻结/隔离/相机与优化器门禁已按原validate执行通过。模型/data/评测配置均保留，只调整新输出路径。

恢复链每组为4GPU导出1860窗口→1GPU官方SIU3R评分→CPU房间配对汇总；不提交训练。afterok依赖及kill-on-invalid-dep保证失败不会继续评分。结果位于新组B1/siu3r及reports/STAGE_A_GLOBAL_RESULTS.md。TensorBoard正式评测点写入新目录，原训练曲线保留。checkpoint与源代码身份见PREPARED.json、CHECKPOINT_SHA256及SOURCE_SHA256SUMS。

新目录为空才可创建；不对旧B1/siu3r/evaluation再次mkdir，不覆盖或删除历史失败证据。重复prepare或重复submit均拒绝。复现准备：python -m stagea.export_recovery --destination <新的空目录>；提交：同命令加--submit。当前具体作业号以SUBMITTED.json为准。

遵守/space/mawb/AGENTS.md：提交后只核对一次调度接收状态，然后结束，不等待GPU首步或持续监控。GPU前后向及全量导出、评分、报告的实际成功待用户通知后核对完成收据。结构A2的共享条件独立优化轨迹差异不由本次导出作用域修复解决，也不因评测恢复而升级其因果结论。

## 实际提交与唯一状态核对

```json
{
  "time": "2026-11-24T08:43:02.080619+08:00",
  "status": "ACCEPTED_GPU_UNVERIFIED",
  "jobs": {
    "A1": {
      "export": "87332",
      "score": "87333",
      "report": "87334"
    },
    "A2": {
      "export": "87335",
      "score": "87336",
      "report": "87337"
    }
  },
  "resources": {
    "export": "4GPU/128G/18h limit",
    "score": "1GPU/48G/12h limit",
    "report": "CPU/48G/2h limit"
  },
  "training_repeated": false,
  "polling_stopped": true,
  "single_scheduler_check": [
    "87332|StageA_A1_export_fix|RUNNING|3090|3dimage-11|gres/gpu:4|3dimage-11",
    "87335|StageA_A2_export_fix|RUNNING|3090|3dimage-11|gres/gpu:4|3dimage-11",
    "87337|StageA_A2_report_fix|PENDING|3090,4090,a6000||N/A|(Dependency)",
    "87336|StageA_A2_score_fix|PENDING|3090,4090,a6000||gres/gpu:1|(Dependency)",
    "87334|StageA_A1_report_fix|PENDING|3090,4090,a6000||N/A|(Dependency)",
    "87333|StageA_A1_score_fix|PENDING|3090,4090,a6000||gres/gpu:1|(Dependency)"
  ]
}
```

修复提交cb6e296；两组导出均在3dimage-11各占4GPU，后续评分/汇总等待依赖。RUNNING只表示调度接收，尚未核实GPU前向或正式导出成功。已停止轮询，等用户通知完成后再核对。原87011/87015训练及旧失败日志保留。
