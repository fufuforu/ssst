# OME V1 — Residual Token Admission

冻结89557最终权重的推理期实验。实现、CPU正确性与资产校验已经完成；**GPU门禁和正式对照结果须以run完成收据为准，CPU通过不代表实验假设成立。**

先读[实验设计与代码修改说明](PROTOCOL_ZH.md)。核心入口：[Admission](source/streamid/admission.py)、[Model接入](source/streamid/model.py)、[实验驱动](experiment.py)、[汇总分析](summarize.py)。GS-aware OME、重建/理解/身份模块沿用原源码；无训练、新参数或新权重。

运行：`sbatch evaluate.sbatch`。8rank GPU门禁→长序列13组×12场景→短窗口5组×1860→自动汇总；失败关闭。`run/COMPLETE.json`、`SUMMARY.json`、`RESULTS_ZH.md`、两张PNG为最终产物；无COMPLETE时不认定实验完成。CAPACITY_FAILURE独立披露。提交记录见SUBMISSION.json（生成后）。

来源与校验：BASE_SOURCE.json、OFFICIAL_WEIGHTS.json、ASSET_VALIDATION.json、CPU_VALIDATION.json、STREAMS.json、SOURCE_SHA256SUMS。完整源码快照保留原绝对路径；运行需服务器上的数据、teacher/SAM权重、环境及固定gsplat扩展，未上传这些大资产。旧89529分支仅作Git历史起点，本目录实际源码和权重来源是89557。旧目录与正在使用的服务均未改动。

GitHub：`fufuforu/ssst`，`research/ome-v1-residual-admission-20261207` 分支，本目录位于 `research/ome_v1_residual_admission_20261207`。正式结果生成后再同步；本次先发布代码、协议和已完成验证，不预填结果。
