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
