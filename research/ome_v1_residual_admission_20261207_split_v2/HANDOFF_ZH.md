# OME V1：并行评测交接（2026-12-07 11:38）

用户授权利用17节点8张4090和16节点A6000加速。旧89571已CANCELLED，27个已完成长序列报告原样SHA256迁移，不重复计算；未落盘的在途例重新从该例起始执行。旧目录保留。

## 当前有效作业（提交后单次接收快照）

- **89587**：RUNNING，3dimage-16，4×A6000，剩余长序列（12场景×13组，含27个恢复例）。16另4张卡由其他用户占用，没有申请或干预它们。
- **89588**：RUNNING，3dimage-17，8×4090，1860短窗口×5组。
- **89589**：PENDING / Dependency，CPU自动汇总，afterok:89587:89588。

RUNNING只表示调度启动，新拆分作业GPU门禁尚未核实；不表示已完成。每套各自重新做门禁并隔离输出。没有重训，冻结89557 step4172，所有组与阈值不变。不要重提旧89571，不要将89585/89586的test-only编号当实际提交作业。

## 路径与来源

当前根 `/space/mawb/ome_v1_residual_admission_20261207_split_v2`。旧根 `/space/mawb/ome_v1_residual_admission_20261207_v1` 为只读来源。核心source逐字节相同，原来的CPU与GPU证明仍有参考价值；新driver的恢复控制流另由MIGRATION_VALIDATION.json检查。source只有V1新增admission.py和model.py接入，重建/理解/ID/OME算法未改。

GitHub同分支 research/ome-v1-residual-admission-20261207，新目录 research/ome_v1_residual_admission_20261207_split_v2 。本轮发布代码/迁移收据/提交状态，不发布未完成的最终结果。先读README.md；PROTOCOL_ZH.md继承V1实验定义，旧资源信息由README和SUBMISSION覆盖。

## 为什么拆分硬件

已完成32Context长序列step峰值allocated约28.459GiB（reserved约30.7GiB），4090只有24GB，因此不能把完整长序列直接搬到17。长序列仍全是A6000（已有27例来自15，余下来自16）；短窗口五组全是17节点4090。两套内部硬件一致，两套之间不直接比较耗时/显存。汇总文档明确记录这种边界。

## 执行和收据

long.sbatch、short.sbatch分别执行封存检查→GPU gate→对应suite。run/gates/long（4rank）与run/gates/short（8rank）隔离门禁/阶段完成/失败收据；run/long和run/short保存逐例。summary.sbatch依赖两作业afterok，verify_completion.py核实全部12rank收据与GPU型号后调用summarize.py。最终run/COMPLETE、SUMMARY、RESULTS_ZH及两张PNG。

恢复逻辑只重用校验通过的完整例，ErrorAfter已有报告恢复逐帧quota供后续Random/Geometry/ErrorBefore；元数据不符拒绝。migration/COMPLETED_CASES.json提供27份原始报告hash与来源；验证恢复时不覆盖已有文件。SOURCE_SHA256SUMS封存140个文件；迁移结果hash由validate_seal.py另核对。所有写入/缓存仍在/space/mawb。

## 后续

已完成有界接收核对，停止轮询，不等GPU门禁/首例。用户下一次“检查/跑完”再查89587/89588/89589、日志、两suite门禁与逐rank完成、最终汇总；不要因继承的旧PENDING或旧作业状态重提。若工程错误先定位，避免改正在运行的封存源。最终结果完成审核后同步同一GitHub分支，无需重复询问（原请求已授权）。

粗略耗时：并行后预计数小时，暂按约3–6小时理解；短窗口新硬件吞吐尚未核实，不能当保证。原2卡串行20–28小时估计已不再适用。
