# 已迁移：89571已取消

当前有效作业89587（16节点4A6000）/89588（17节点8×4090）/89589（依赖汇总）；已保留27例。见 ../ome_v1_residual_admission_20261207_split_v2/HANDOFF_ZH.md 。下文是迁移前历史快照。

# OME V1 交接：动态Token Admission（2026-12-07）

当前实现、CPU与资产检查完成，正式实验 **89571已接收，单次核对为PENDING，尚未分配节点**。申请2×A6000 48GB、8CPU、128GiB RAM、48小时上限。不是新的训练；权重固定89557 step4172。GPU门禁未核实、正式结果未产生，不能声称已验证OME V1有效。

## 位置和代码

工作根：`/space/mawb/ome_v1_residual_admission_20261207_v1`。GitHub： https://github.com/fufuforu/ssst/tree/research/ome-v1-residual-admission-20261207/research/ome_v1_residual_admission_20261207 。先读README.md、PROTOCOL_ZH.md。

已有源码只改source/streamid/model.py推理step和reset，新增source/streamid/admission.py。原GS-aware双向OME、重建、理解与ExplicitID源码未动，所有候选先更新历史，之后只筛选当前Token。新ID/不确定路由/不可见足迹保护；已有路由用历史回渲RGB、预测深度与alpha残差，经Child GS批量投影映射到Token并作重复覆盖折扣。无可学习参数，无GT几何输入，无固定Top-K/比例。

SOURCE_SHA256SUMS封存130个源/协议/收据文件，启动前校验。CPU_VALIDATION.json、ASSET_VALIDATION.json、CODE_VALIDATION.json记录已完成检查；CPU不代替GPU门禁。已校验22046个RGB/标签文件与模型/teacher SHA；runner实际读取时再验证RGB/标签hash。源码之外checkpoint/data/环境为已存在资产，不上传GitHub。

## 执行和实验

只实际提交89571；89569/89570是sbatch --test-only返回的调度试算编号，没有提交其他实验。最初8×A6000整节点方案改成2卡独立场景分片，算法和样本不变；不要把Git早期提交的8卡脚本当当前作业。

自动流水线：固定输入检查→2rank GPU门禁→12场景×13长序列组（32Context+4Novel，2/8/16/32前缀，阈值.25/.75/1.5）→1860窗口×5短序列组（2Context+4Novel，阈值.75）→summarize.py。8卡训练world=8元数据仍用于核实89557来源，并不要求推理8卡。

All Admission是完整预算参考。Random/Geometry/ErrorBefore按ErrorAfter逐帧动态数量重放预算，保护项超量不删，超过5%累计偏差明确披露。诊断记录更新前后历史单独回渲误差，绝不包含当前候选。报告五种重建/理解范围、逐帧Token/GS、GPU时间/显存、scene字节和未压缩backbone KV。预测辅助相机保持原因果顺序；GPU门禁验证中途评测后续帧GS不变。GPU门禁任意工程错误停止；ID容量/OOM独立记录，汇总不静默丢失败场景。

输出：run/GPU_GATE_rank*.json，GATE_COMPLETE_rank*.json，EXPERIMENT_COMPLETE_rank*.json；run/long、run/short逐例；SUMMARY.json、RESULTS_ZH.md、quality_memory.png、memory_growth.png、COMPLETE.json。仅有RUNNING不等于GPU门禁通过。89567基线重放超预设容差会标BASELINE_MISMATCH，不允许可行性成功结论。完整对照规模约9456例，不是CPU冒烟成绩。

## 接手检查

按工作区AGENTS.md，提交后已经做完一次有界接收检查，停止轮询；当前不等待GPU首步/门禁/结果。等用户“检查/跑完”后才读取最新sacct、logs/OMEV1-89571.*、门禁与逐rank收据、最终COMPLETE和报告。不要仅凭此处PENDING重提、覆盖或重训。若工程故障，先核对真实错误再在独立重试目录修复，不改正在运行的封存源。

用户已授权GitHub同步代码和实验结果。代码、协议、CPU收据已发布；正式结果还未完成，后续完成并审核后把SUMMARY/RESULTS/图及最终验证收据同步同一分支，无需重新询问许可。不要上传checkpoint、原始数据或运行环境。GitHub连接器可用；本地无gh CLI。publication/prepare.py、UPLOAD_ENTRIES.json与PUBLISH.json提供发布记录。
