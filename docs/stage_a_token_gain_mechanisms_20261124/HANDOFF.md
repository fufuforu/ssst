# 运行与交接

分支 `research/stage-a-token-gain-mechanisms-20261124`。代码 `stagea_gain/`，测试 `tests/test_stagea_gain.py`。运行根 `experiments/stage_a_token_gain_mechanisms_20261124_v1`，下称RUN。

- `python -m stagea_gain.reuse`：已完成CPU复用16窗口几何，结果 `cpu_reuse16/`。
- `python -m stagea_gain.analyze`：已完成正式质量和缓存几何统计，结果 `reports/`。
- `python -m stagea_gain.regions --scope reuse16 --out <新目录>`：已完成公共区域小范围验证，结果 `regions_reuse16/`。
- `python -m stagea_gain.prepare`：核对三份checkpoint SHA256和GT共同协议，选择新32房间，封存源码/配置/数据引用和sbatch，不覆盖已封存目录。
- `python -m stagea_gain.submit`：只允许提交一次；并行的单GPU冻结诊断与CPU全量区域统计，报告afterok依赖两者成功。提交后一次有界squeue收据并停止。

运行Python：`/space/mawb/anaconda3/envs/tokengs/bin/python`。封存作业设置 STAGE_GAIN_REPO 和 STAGE_GAIN_RUN，PYTHONPATH为RUN/source；不会读取当前dirty模型代码。原模型快照 `experiments/stage_a_20261123_v1/A2/model_code`，数据快照和只读SAM缓存继承原配方；三个checkpoint路径及完整哈希见 `stagea_gain/common.py` 和RUN/SOURCE_CHECKPOINT_SHA256。没有任何optimizer/model backward，贡献统计仅对辅助逐GS颜色求导，冻结模型版本/梯度守卫检查零参数更新。

关键验收：`gpu/COMPLETE.json` 应为48窗口/40物理房间/3组/零更新；三份 `*_FROZEN_MODEL.json`；`REPLAY_CHECKS.json` 检查旧16状态对官方PNG渲染量化一致；`regions_full/ANALYSIS_COMPLETE.json` 应为142物理房间；`reports_complete/COMPLETE.json`。仅RUNNING/PENDING不表示上述检查通过。

GPU输出每窗口新32状态、三组浮点RGB/Depth/alpha、六视角逐GS贡献、几何辅助NPZ和GT；CSV保留逐Token以及逐窗口指标。后处理包含覆盖/间距归一化、贡献与ESS、加权/不加权GS表面距离CDF、RGB/Depth区域收益图、GT属性选择的典型区域图。所有新增输出独立，禁止覆盖原Stage A与A2。

未完成/不可声称：完整Mesh误差、严格参数量匹配因果归因、多训练种子验证、实际删冗余GS干预、Context-only复杂度预测器、收益的几何/外观因果百分比分解。它们未包含在本次只读实验中，不应填造结果。

作业号和一次调度状态见随后附加收据。若报错，检查失败日志后修复明确工程错误，另建重试目录；禁止看到历史PENDING就重复提交。遵循 `/space/mawb/AGENTS.md` 的提交后停止轮询约定。

## 一次提交收据

```json
{
  "time": "2026-11-24T12:08:49.117336+08:00",
  "jobs": {
    "gpu": "87371",
    "regions": "87372",
    "report": "87373"
  },
  "status": "SUBMITTED_GPU_EXECUTION_UNVERIFIED",
  "single_scheduler_check": [
    "87373|TokenGain_report|PENDING|3090,4090,a6000||N/A|(Dependency)",
    "87372|TokenGain_regions|PENDING|3090,4090,a6000||N/A|(None)",
    "87371|TokenGain_gpu|PENDING|3090,4090,a6000||gres/gpu:1|(None)"
  ],
  "resources": {
    "gpu": "1 GPU;8 CPU;96GiB RAM;12h limit;3090/4090/A6000",
    "regions": "CPU only;8 CPU;48GiB RAM;6h limit",
    "report": "CPU only;8 CPU;48GiB RAM;6h limit;afterok GPU+regions"
  },
  "training": false,
  "existing_jobs_modified": false,
  "polling_stopped": true
}
```

已停止轮询，等用户通知完成后再检查。GPU首步和完整推理尚未验证。

## 作业检查更新

87372 全量区域分析已完成：1860窗口、7440 Novel视角、142物理房间、476160图像块，458404块进入完整条件分析。没有重训。

87371 单3090、节点3dimage-11运行10分28秒后失败：第一个窗口的缓存A0状态重放与正式导出图像不一致，uint8平均绝对差2.57884、最大81，未通过门槛0.1/3。尚未完成任何窗口的完整GPU贡献/ESS测量，87373自动汇总因依赖失败取消。根因仍需区分缓存状态生成与渲染路径差异，不能放宽阈值掩盖问题。此前16窗口表格只是缓存状态描述，其与原正式A0的可比性未获验证；不能据此确认checkpoint机制结论。全量区域统计来自正式PNG，独立于这份A0缓存，不受该门禁失败影响。

全量新发现：控制基础RGB误差、Depth AbsRel/覆盖、平均深度、其余复杂度和房间固定效应后，法向多样性与Depth MAE降低呈正相关。每1SD，A1系数+0.001309m（CI [0.000625,0.002010]），A2+0.002761m（CI [0.001717,0.003790]），两者BH q=0.002999。它是Oracle局部法向分散与深度收益的条件关联；不能等同多表面标签，也不能证明独立Token表征的因果作用。RGB收益与纹理/边界/法向三项在两组均未通过BH q<0.05。

A2区域原始收益符号的房间等权比例：RGB和Depth都改善35.52%；仅RGB改善29.57%；仅Depth改善17.79%；两者都未改善17.13%。这些是逐块差值符号，不是逐块显著性检验，也不是因果收益分解。

原始统计与图见 evidence/full_regions/；228MB逐块CSV保留在RUN/regions_full/REGIONS.csv。当前未重提作业，未修改任何既有训练；已停止轮询。


## GPU诊断最终完成核查

87395/87396均COMPLETED0:0，48窗/40房间/3组完整，864视图重放最大误差1LSB，144窗口alpha*T数组有限非负且守恒检查通过；零参数更新。报告已生成，详见docs/stage_a_token_gain_mechanisms_20261124/RESULTS_VERIFIED_48WINDOWS.md及其verified_48windows/VERIFIED_COMPLETE.json。未重新提交任务。
