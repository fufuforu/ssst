# A2：严格按SIU3R Target6口径补全11项

用户要求指标一列、结果一列。此前将纯Novel4当成论文Novel Views列不准确。本地官方data/scannet/val_pair.json全1860组均为Context2包含于Target6（另4帧），dataset逐条使用target_ids，Evaluator不排除输入帧。Context2和Target6同时是论文对比的帧集合；A2模型的理解预测路径仍是自身的GS表示，未为此更改模型。

冻结基线：A2 epoch4、4096×16、256维，SHA256 `2eb83d98a12779bd763a99d632043f92f09c1d79c929cd8ad7211b90aba530fe`。不训练、不重新前向、不改原评测结果。

已知8项：重建5项在每视图等权、每窗口2+4帧数量固定时，精确等于Context2均值/3+Novel4均值×2/3；输入理解3项直接复用原已完成官方评分。理解值保留论文0–1单位。

缺失3项：Target6的mIoU_s/mAP/PQ不能由Context/Novel均值混合恢复，尤其mAP必须按全量对象/帧范围重新计算。使用原baseline256_fresh4/B1/siu3r/evaluation/all内已导出的Target6分割PNG及该六帧独有pred.json置信度，不使用Novel4 pred.json。

独立运行根experiments/a2_siu3r_target6_20261124_v1；分支research/a2-siu3r-target6-report-20261124；代码stagea_target6。独立1860个场景目录，只链接原四类seg子目录。官方Evaluator pin8ea80166be76854f938e90521f1a5b688b755c87；--no-image-depth --device cpu，全部原生分割统计与实例AP，避免额外GPU占用。16CPU/128GiB内存，12h上限；没有模型权重更新。

prepare.py验证所有窗口目标/输入帧数、分割文件数和pred.json存在，封存源码SHA。score.sbatch先计算target6_segmentation.json，再运行report.py，验证同时计算的Context3项与原值差<1e-5，生成PAPER_ALIGNED_11.json/csv/md。完成状态COMPLETE前，Target6三项必须标Pending，禁止填Novel4或估计值。

提交后一次有界状态核对即停止轮询，遵循/space/mawb/AGENTS.md。未提交新训练、未更改已有refiner/续训作业。作业号及状态见随后收据。

## 提交收据

```json
{
  "time": "2026-11-24T14:23:07.616889+08:00",
  "job": "87392",
  "purpose": "A2 Target6 official segmentation then paper-aligned11 report",
  "resource": "CPU16,128GiB,no GPU,12h limit",
  "no_training": true,
  "no_new_inference": true,
  "status": "SUBMITTED_EXECUTION_UNVERIFIED",
  "single_scheduler_check": [
    "87392|A2_Target6_paper11|PENDING|3090,4090,a6000||N/A|(None)"
  ],
  "polling_stopped": true
}
```

已停止轮询，等用户通知完成后再检查。

## 正式完成

87392 COMPLETED0:0，用时2:47:15。PAPER_ALIGNED_11.json状态COMPLETE，Target6三项理解已补全；Context3项一致性门禁通过。理解沿用0–1单位。没有重训或新模型前向。
