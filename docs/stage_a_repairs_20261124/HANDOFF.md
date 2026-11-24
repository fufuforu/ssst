# Stage A 汇总与 Token 收益诊断修复

分支：repair/stage-a-reports-and-token-gain-20261124。独立运行根：experiments/stage_a_repairs_20261124_v1。未修改任何正在训练/导出/评分的旧快照、配置或checkpoint。

## 汇总修复

87344失败原因已复现：SIU3R context_map/target_map是含map/map_50等内容的字典，旧代码直接float(dict)。stagea_next/report.py新增统一标量提取，取map而不是AP50，保留原始完整官方JSON；对照基线的AP也经相同提取，拒绝缺键/非有限数。兼容已是标量的旧结果。

增加--out将修复结果写到新目录，完成收据亦写到--out，不覆盖原失败目录或伪造旧作业成功。eval_only基线不要求新增训练日志、费用记录明确0次新增训练。Markdown表格行格式修正。

原A2基线已在CPU实际重跑成功：本运行根reports/baseline/含COMPLETE.json、RESULTS.md、UNDERSTANDING_RESULTS.json、UNDERSTANDING_COMPARISON.json、全逐帧CSV、房间Bootstrap95%CI。原评分87343不重跑，87344失败日志保留。

续训和1024维的报告分别依赖原评分87348和87365。新汇总作业被接受后，仅取消尚未启动的旧汇总87349/87366，替换成新CPU作业。训练87346/87363、导出87347/87364和评分87348/87365均不动；refiner链87381–87390以及Target6补评87392不动。

## GPU诊断修复与证据边界

旧87371的缓存A0渲染与正式导出平均uint8差2.57884、最大81；未完成贡献/ESS。CPU核对发现，同一缓存GS重放与其原局部BASELINE_IMAGES.npz之间平均float差5.58e−5、最大2.44e−4，符合原图float16保存误差；GT与局部GT也符合float16误差。由此确认缓存确实对应局部探针基线，但不能冒充正式A0状态。尚未把差异唯一归因于某个算子或参数，不能仅降低重放阈值。

重试策略：A0原1024×64模型使用正式导出时的原model_code和原sprecon安装器，逐窗口冻结前向重新提取GS/Anchor，完全不使用局部A0缓存作为测量状态；局部缓存仅作差异审计。A1/A2复用正式保存的16窗口状态，其余32窗口从各自原checkpoint生成。各arm在独立Python进程顺序运行，共用单GPU，避免原A0与后续预算泛化实现的模块缓存混用。

选择与预算完全不变：48窗口/40物理房间，3个原epoch4 checkpoint，每个65536GS；Context2输入、Novel4独立区域评价、六视角GT深度可见表面。没有重训、TTO或新GS容量干预。

门禁增强：每个窗口全部六视角都与各自正式PNG比较，mean uint8差<0.1且max≤3，阈值未放宽。输入RGB SHA、帧顺序、GT相机和K与正式manifest一致；GT跨arm一致。失败检查先保存json再报错；不筛掉失败窗口、不静默跳过。逐GSalpha*T贡献守恒、无优化器、参数requires_grad/grad/version守卫均保留。

每arm保存*_REPLAY_CHECKS.json、*_GEOMETRY_AND_UTILIZATION.csv、*_TOKEN_GEOMETRY.csv、*_FROZEN_MODEL.json、*_LEGACY_CACHE_AUDIT.json和*_COMPLETE.json。CPU汇总合并144条窗口记录、48/40范围，重新生成有效机制图及ESS/加权表面距离。原16窗口A0缓存几何仅保留历史描述，不能继续充当严格官方模型对照；这不自动否定原局部干预自身的配对结果。

原87372全量区域分析1860窗口/142房间已完成，本次只通过gain/regions_full只读链接复用，不重新分析PNG。旧GPU失败目录和旧结果保留。

## 运行与验收

代码stagea_repair/、stagea_gain/repair_gpu.py；stagea_next/report.py修复。源码/配置/原模型关键文件SHA清单及checkpoint引用在本独立运行根。CPU新AP解析3项测试和原几何4项测试须通过；原A2基线CPU完整报告已通过。新的GPU重放和ESS仍必须等实际作业运行验证，不将代码修改或RUNNING当成重放通过。

本次提交应为2个替换CPU报告、1个单GPU诊断、1个依赖GPU成功的CPU合并/绘图。按/space/mawb/AGENTS.md仅一次调度接收核对后停止，等待用户通知再检查。GPU门禁若仍失败，读取已保存的逐视图差异与源状态审计后继续定位，禁止绕过门禁。

## 实际提交

```json
{
  "time": "2026-11-24T14:44:35.047869+08:00",
  "jobs": {
    "report_continue": "87393",
    "report_wide": "87394",
    "gain_gpu": "87395",
    "gain_report": "87396"
  },
  "cancelled_only_pending_faulty_reports": [
    "87349",
    "87366"
  ],
  "unchanged_training": [
    "87346",
    "87363",
    "87382",
    "87386"
  ],
  "unchanged_export_and_score": [
    "87347",
    "87348",
    "87364",
    "87365"
  ],
  "baseline_report_repaired_on_CPU": true,
  "reused_completed_full_regions": true,
  "resources": {
    "gain_gpu": "1GPU/8CPU/96GiB;3090/4090/A6000;12h limit",
    "gain_report": "CPU;64GiB;6h limit",
    "other_reports": "CPU;64GiB;2h limit"
  },
  "status": "SUBMITTED_GPU_GATE_UNVERIFIED",
  "single_scheduler_check": [
    "87396|StageA_repair_gain_report|PENDING|3090,4090,a6000||N/A|(Dependency)",
    "87395|StageA_repair_gain_gpu|PENDING|3090,4090,a6000||gres/gpu:1|(None)",
    "87394|StageA_repair_report_wide|PENDING|3090,4090,a6000||N/A|(Dependency)",
    "87393|StageA_repair_report_continue|PENDING|3090,4090,a6000||N/A|(Dependency)"
  ],
  "polling_stopped": true
}
```

GPU严格门禁尚未验证；已停止轮询，等用户通知完成后再检查。

## GPU诊断最终完成核查

87395/87396均COMPLETED0:0，48窗/40房间/3组完整，864视图重放最大误差1LSB，144窗口alpha*T数组有限非负且守恒检查通过；零参数更新。报告已生成，详见docs/stage_a_token_gain_mechanisms_20261124/RESULTS_VERIFIED_48WINDOWS.md及其verified_48windows/VERIFIED_COMPLETE.json。未重新提交任务。
