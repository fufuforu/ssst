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

## 研究目标与当前实现细节

本阶段只验证三件事：历史Token经OME能否吸收当前帧信息；更新后残差是否优于几何距离/更新前残差；能否保持重建与理解性能并减少Memory增长。不训练Admission Head，也不因测试结果不好就改权重重训。

执行顺序：当前RGB→原重建/理解分支→原ExplicitID分配→全部候选参与原GS-aware双向OME→仅更新后的历史Token回渲当前预测视角→批量投影候选Child GS到残差图→动态接收当前候选。历史更新保留，未接收候选不进入场景记录；原ID原型记忆与backbone KV仍保留。

像素需求D为RGB L1/0.08、有效高置信度预测深度log差/0.10、未覆盖量(1-alpha)/0.50三者最大值，截断0..4。每个候选16个Child GS，每个椭圆9点采样，按opacity、投影面积、可见性和颜色一致性聚合Token需求。复用gsplat批量投影、现有SH1与Renderer，不逐Token渲染。8像素网格、0.10 log-depth分层、独立ID/Stuff路由的覆盖账本折扣重复覆盖。分数超过阈值才接收，没有固定比例或固定Top-K。

新ID显著成员（>=0.05）保护，包括非最大成员对应的新ID；首次出现的Stuff路由保护；关联弱/模糊、全零成员、无可靠可见足迹、近透明等保守保护。ID0有效，不能当未知。遮挡不作为“无需信息”的证据；不可靠预测深度不做硬遮挡判断。低置信度保护可能限制压缩，必须在报告中分析。原Stuff不参加Thing-ID OME的行为保持。

GT panoptic仅传入指标计算；Admission只用当前RGB、因果预测相机/K、学生预测深度与teacher置信度，不读GT深度/位姿/K。Novel RGB只用于原有独立因果辅助相机和评分，不更新任务场景。中途评测保存恢复live cache/RNG，原GPU门禁已验证后续帧GS逐位一致；拆分作业会重新验证。

## 固定实验与指标

| 套件 | 数据 | 组别/阈值 | 计划逐例报告数 |
|---|---|---|---:|
| long | 12个不同physical scene，32Context+4Novel；评测2/8/16/32前缀 | All一次；其余四类各0.25/0.75/1.5 | 156 |
| short | 原冻结1860窗口，2Context+4Novel | All一次；其余四类各0.75 | 9300 |

四类压缩策略为Error-After、Error-Before、Geometry、Random。Error-After按残差阈值动态决定数量；另外三类重放同窗口同阈值Error-After逐帧新增数量，按各自分数选取。所有组执行同样保护，保护项超预算不删，记录超量；累计偏差>5%不视为严格匹配。All始终全接收，是完整预算参考，不声称与压缩组预算相同。

两种误差组均使用更新后的候选Child GS，差异是回渲的历史在OME更新前还是更新后；Error-After还有覆盖折扣，因此最终差异不能完全归因于残差来源一个因素。误差组诊断性回渲before/after两次，均计入step时间；部署关闭diagnostic_before_after后只需一个历史阶段，不能混淆两者速度。

报告Online Context、Final Context、Novel、Online All、Final All的float PSNR/SSIM、mIoU、T-mIoU、T-SR，以及逐帧新增/累计Token、GS、scene存储、backbone KV、step时间与CUDA allocated/reserved峰值。T-SR是原可见帧非空指标，不等同正确跟踪率。Token压缩不等于整体GPU显存同比下降，因为backbone KV不压缩。

探索性可行性标准在运行前固定：32Context时Token减少>=20%，Novel PSNR损失<=0.3dB、SSIM<=0.01、mIoU/T-mIoU各<=1个百分点，且12场景全部完成。不是统计等效性证明；阈值全部报告，不能只选最好成绩。仅历史回渲的before/after RGB L1配对统计用于检查信息吸收。

## 基线、权重与关键文件

- 权重：`/space/mawb/streamvggt_novelcamgrad_multidistill_20261206_v1/run/checkpoints/step_004172/model.pt`，SHA256 `3c14205e702b505b73db0ea6348ed6ab9db0090fe333581dc61ebd1d9574a062`。
- teacher：`/space/mawb/streamvggt_motip_v1_20261129/weights/model.safetensors`，SHA256 `0ef9e440589da4f60445b463aec2174321ecc070cfe7939b14150e2bb0a5ed29`。
- 实际模型源89557，原正式评测89567；旧89529只是Git历史来源，不能当本轮权重。
- 冻结pair/data审计根：`/space/mawb/streamvggt_2view_a2causal_siu3r1860_eval_20261204_v1`。pair SHA256 `0f130b5e958e377b3e8c9ce3dd2b0afec738b513ab210f8b62da16ed00eb01a7`。
- 原89567 All6 Online参考：PSNR25.286975、SSIM0.796677、mIoU0.481549、T-mIoU0.453998、T-SR0.844681。完整原收据在reference/BASELINE_89567.json，绝非本轮Admission结果。
- 新All重放相对89567容差：PSNR0.02dB、SSIM0.001、mIoU/T-mIoU各0.002、T-SR0.005。超出会标BASELINE_MISMATCH，不能认定Admission成功。

阅读顺序：README.md/PROTOCOL_ZH.md→source/streamid/model.py与admission.py→ome.py/gaussian_geometry.py（未改）→experiment.py（run_group恢复与suite入口）→summarize.py→verify_completion.py。runtime.py使用已存在Python3.11/torch2.7环境；登录节点默认Python3.8不能代替GPU运行环境，CPU脚本需要torch时使用`python3 runtime.py ...`。固定renderer由source/streamid/runtime.py校验加载，禁止无意触发新编译或替换算子。

已完成验证：CPU_VALIDATION.json（路由/足迹/遮挡、真实Model/OME/ID全接收及零阈值等价、reset隔离）；ASSET_VALIDATION.json（22046个RGB/标签文件、模型与teacher校验）；旧GPU gate（两rank真实渲染、非零阈值、缓存继续）；MIGRATION_VALIDATION.json（源树相同、完整例复用与quota恢复）。这些不替代新作业的GPU门禁和正式实验结果。

## 下一次用户要求检查时的操作清单

1. 一次核对89587/89588/89589的sacct状态与退出码，不凭旧文档RUNNING判断进度。
2. 查看logs/long-89587.out/.err、short-89588.out/.err、summary-89589.out/.err；查看run/gates/long与short下FAILED_*，避免只看空stderr。
3. long核对4份GPU_GATE、GATE_COMPLETE、EXPERIMENT_COMPLETE；short核对8份。GPU_GATE必须passed；汇总任务会验证实际GPU型号和world。
4. 统计run/long/*.json应156份、run/short/*.json应9300份；逐例状态区分COMPLETED/CAPACITY_FAILURE/REFERENCE_FAILED，不把文件存在等同成功，不静默删失败例。
5. 核对最终run/COMPLETE.json、SUMMARY.json、RESULTS_ZH.md、quality_memory.png、memory_growth.png。确认两套均完成、预算偏差、89567重放、保护数量、历史更新前后误差、配对对照和阈值曲线，再回答三个研究问题。
6. 若上游真实失败，89589的afterok可能保持依赖等待；先定位错误并在独立重试目录修复/恢复，保留完整报告，按新上游关系处理汇总。禁止为“缺少最终文件”直接重复全部实验。
7. 审核最终结果后同步GitHub同分支新目录，上传报告/图/验证收据；不要上传权重、数据、optimizer或环境。GitHub连接器可用，本地无gh命令；publication保存发布条目，PUBLISH.json记录最后代码提交。

本文写作未重新查询调度或读取新增实验结果；作业状态和GPU未核实描述均引用11:38接收快照。代码发布提交为`5f7da1567b105541604ea3061387b91bf2f651cd`，文档更新会形成后续提交。具体剩余时间须在用户下一次检查授权下按实际吞吐重估，3–6小时仅为拆分时粗估。
