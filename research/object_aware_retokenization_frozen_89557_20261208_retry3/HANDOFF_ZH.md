> 有效新作业90244，2026-12-08 19:45:05北京时间接收PENDING，等待所有3090/4090节点，单节点8卡。90041在R2首步后的指标聚合尺寸不一致而NCCL等待4小时后失败；正式训练/评测0。新8进程CPU回归使用真实107/110字段收据通过，冻结指标正确聚合为1。新增NCCL检查放在GPU流水线最前。原模型/Loss/优化器计算未改，仅指标字段并集与有效计数修复。尚未核实新NCCL及完整门禁；一次接收检查后已停止轮询。

> 最新状态：90041在2026-12-08 19:08:37失败，运行4:10:46，实际正式训练/评测均未开始。R0/R1八rank门禁及确定性/冻结梯度CUDA合约已通过；R2所有rank完成一次预检优化更新后，在指标汇总处因rank1无匹配物体少3个可选诊断key（107vs110字段）导致NCCL ALLREDUCE尺寸不一致，等待4小时后超时。旧聚合metrics不可信，不可据其0.811的冻结字段推断解冻；8份原始STEP_1收据均frozen/original_gradients_absent=1。独立retry3只修复指标schema对齐（全rank有序key并集+每字段存在计数），不改模型/Loss/优化器数学；新增使用真实失败数据的8进程CPU和8卡NCCL回归。正式训练仍为0，不继承不完整预检权重。全3090/4090分区等待单节点8卡，不再固定13节点。

> 资源更新：用户要求同时等待所有3090和4090节点。90041已原地改为Partition=3090,4090，ReqNodeList=(null)，Gres=gpu:8，仍单节点8卡，无重复作业。实际分配型号/节点以后以调度收据和GPU门禁为准。封存源码未修改；旧sbatch中的13/3090资源声明已被调度器更新覆盖。后续如需重新提交，必须显式覆盖 --partition=3090,4090 --nodelist= --gres=gpu:8，或在新快照修改资源头。单次资源变更核对后停止轮询。

> 有效新作业90041，2026-12-08 09:04:49北京时间接收PENDING，请求13节点8×3090。仅新增模块训练，原参数更新0。确定性median替代的CPU精确等价/固定动态支持/冻结反向和AMP测试均通过；完整GPU修复尚未核实。单次接收核对后停止轮询。下次检查90041及本20261208_retry2目录。

> 最新检查（2026-12-08）：89642于02:58:19失败，运行24分21秒；R0/R1八rank门禁通过，冻结Decoder梯度及AMP GPU合约通过。R2在第一次优化更新前因CUDA median(dim)不支持严格确定性模式退出，正式训练更新0。新独立目录retry2将三个Child scale的median(dim)替换为stable sort取中值；数学和有限值输出相同，确定性模式、冻结参数及SSIM用户豁免均保留。新增确定性固定/动态Anchor与冻结梯度专项门禁，全部门禁通过后才训练。新作业号见SUBMISSION.json；旧失败目录完整保留，不恢复全模型微调。

> 最新用户决定：接受已观察到的小幅SSIM基线重放偏差，SSIM保留原阈值和实际差值作告警，不再阻断；PSNR、理解、冻结参数、梯度等检查保持。旧文档中“SSIM必须过原容差才能训练”的描述由本指令覆盖。本轮同硬件R0是主要比较参考，偏差原因不作已确认结论。有效作业89642；此次修改在PENDING并hold时完成，未改运行中源码。

> 最新范围：89630因R0重放SSIM超容差停止，训练更新0；诊断89635已保存PSNR最大差0.01382dB（容差内）和SSIM最大差0.00204（超过0.001）。第一帧已有差异；换原OME并不能消除全部差异。诊断的确定性测试因缺少CuBLAS workspace配置退出。独立retry1恢复原Admission正式评测的torch.use_deterministic_algorithms(True)和CUBLAS_WORKSPACE_CONFIG=:4096:8，不修改任何核心算法/权重或放宽容差；根因尚待实际重放验证。原883张量冻结及Decoder/Renderer梯度GPU合约已在89630通过，新流水线仍先验证R0/R1，失败则停止，绝不在基线失败下训练。新作业见SUBMISSION.json。

> 最新检查：89630已FAILED（16:38:14，运行8分12秒），原生renderer、冻结Decoder梯度专项CUDA及AMP checkpoint回归通过；R0 rank0逐视角PSNR/SSIM基线重放超容差，R2/R3尚未开始训练（更新0）。未放宽容差、未重提训练。独立单卡诊断89635已提交，接收PENDING，根/space/mawb/object_aware_retokenization_frozen_89557_20261207_diagnostic1；比较实际差值、原OME实现替换与确定性策略影响。按AGENTS约定已停止轮询，下次先检查89635诊断输出，再决定修复。

> 有效新作业89630：2026-12-07 16:30:02北京时间提交，接收快照PENDING，请求13节点8×RTX3090。原参数训练更新0；仅新增3393026参数可训练，其余2833317532冻结；R0/R1为零训练对照，R2/R3各训练4172步。883个原checkpoint张量逐位一致与CPU冻结/梯度/AMP合约通过。新的真实GPU门禁及正式训练尚未核实。源码封存hash：2cef51df425c3c6a92953b6da99cf6f66b171db00eebc78f15d05f8b205e9aa0。只做一次接收核对后已停止轮询，下次检查89630及本冻结目录。

# 冻结89557：Object-aware Retokenization中文交接

## 最新用户约束与状态

用户明确要求冻结89557全部原有重建、理解、相机/深度预测、Explicit ID及Gaussian Decoder，仅训练新增Retokenization模块，保留Decoder/Renderer到新增模块的反向梯度。本阶段不做全模型联合微调。

原全模型作业89616已CANCELLED，停止在R0正式训练第73步；其全部文件保留，不使用任何微调结果作为新起点。之前89603、89610分别是已归档的显存清理和AMP checkpoint故障，不恢复它们，也不恢复旧Admission长序列89587。

当前唯一有效目录：`/space/mawb/object_aware_retokenization_frozen_89557_20261208_retry3`。新作业见SUBMISSION.json；提交快照不是GPU验证或正式训练证明。先读README_ZH.md、PROTOCOL_ZH.md、SCOPE_CHANGE.json、validation/FULL_MODEL_FREEZE_CPU.json及本交接。

## 实现与正确性

原89557全部883个checkpoint张量在完整CPU模型中核对逐位一致。可训练参数3,393,026，仅`ome.fusion.*`和`ome.anchor_query.*`；其余2,833,317,532参数冻结（含原StreamVGGT teacher）。原OME仍冻结，新融合层是初始化复制的独立Parameter存储，不共享原OME优化参数。

新增融合继承已验证的物体支持去重、Anchor FPS/覆盖停止、Gaussian Group Encoder、3D RoPE及几何/Color Token融合替换。R2预算匹配冻结R1，R3动态容量。原OME用于冻结R0/R1及不影响实际新表征特征的预算探针。原前端A2/ID/相机/深度/Decoder算法不变，不含RIA。

冻结参数不是no_grad包Decoder。最终scene解码和Renderer保留新Token需要的梯度；专项CPU验证已证明原OME与Decoder参数更新前后逐位不变、旧参数无梯度、Decoder输出可导且反向hook非零、新融合和Anchor Query获得非零梯度并更新。18项核心测试与bf16 checkpoint前向/梯度回归也通过。

原Loss定义、权重、监督视角和理解几何梯度隔离保留。因为参数冻结，部分理解/蒸馏Loss成为常数是预期，不为强行训练而修改梯度隔离。R2/R3继续真实使用压缩重新组织后的场景作历史/当前/Novel渲染监督。

## 实验与预检

- R0/R1：0步训练，原89557冻结基线和满足新保护规则的筛选对照。
- R2/R3：同89557和相同新增参数初始化，只训练新增模块，各4epoch/4172步，8rankbatch8，seed42，8337窗口、2Context+2Novel。
- 评测原1860窗口2Context+4Novel，补充LPIPS、各scope、物体覆盖、历史质量及预算配对。R2额外运行R1_at_R2_weights、R3_at_R2_weights，共六路径11160报告。
- R1_at_R2_weights必须与独立R1逐窗口指标及Token完全一致；严格控制原预测和分数不随新增参数训练变化。

新GPU门禁不能复用旧全模型门禁：原renderer梯度验证→冻结专项真实CUDA合约及AMP回归→R0/R1八rank零训练初始重放→R2/R3各八rank三步独立预检（含LPIPS、真实压缩、RGB/历史/Novel Loss到新模块的梯度审计、冻结Decoder反向hook、原参数无梯度和前后摘要一致、新参数更新、新模块/分区优化器checkpoint回读、真实RGB-only自由推理和预算对照）。全部通过才进入正式训练。

`frozen_pipeline.sbatch`：门禁→R0/R1评测→R2训练/三路径评测→R3训练/评测→summarize_frozen.py→publish.py。所有输出、缓存、checkpoint在本独立目录。外部基线权重、teacher、数据和共享Python环境只读。节点13、8×3090，32CPU/240G/120h。不要干预17节点RIA。

## checkpoint与恢复

每组run/R2、run/R3保存CHECKPOINT.json、checkpoints/step_xxxxxx/new_modules.pt以及rank0..7.pt优化器/RNG分区。只保存新增模块，不重复写入原模型。每次恢复先从89557加载冻结原参数，再严格载入新模块，核对冻结摘要、world和optimizer参数分区、RNG。

原冻结摘要在训练前后必须一致；teacher源文件固定hash且所有teacher参数始终requires_grad=False，不单独复制teacher权重。全部旧参数每步必须无grad。日志grad/new_fusion_group_encoder才是新group encoder梯度，旧grad/ome_group_encoder应为0，因为它属于被冻结的原OME。

不要把预检的三步新模块权重当正式训练初始化。正式训练从共同原89557及原新模块初始化开始。

## 用户下次检查时

1. 从SUBMISSION.json获取新作业号，只核对有效作业sacct、日志及validation/run/evaluation下FAILED收据，不凭旧状态重复提交。
2. 查validation/FROZEN_CONTRACT_CUDA.json、AMP_CHECKPOINT_CUDA.json、controls八rank门禁、R2/R3各八rankGATE和COMPLETE。检查冻结摘要、Decoder梯度和新模块更新证据。
3. R2/R3应各4172正式更新，原模型更新0。R0/R1的run/COMPLETE只表示无需训练，不等于评测完成；评测必须有各rank完成数和全部窗口报告。
4. 最终验证所有11160报告COMPLETED、R0原89567容差、R1与R1_at_R2_weights精确相同、R2逐窗口预算、R3覆盖/效率、历史视角质量。阅读results/SUMMARY.json、RESULTS_ZH.md、COMPLETE及报告hash、PNG。
5. 若工程失败，保留旧目录及报告，先定位再独立快照修复；不得恢复旧全模型微调，更不能因缺最终结果重复已完成训练/评测。
6. GitHub目标为新分支research/object-aware-retokenization-frozen-89557-20261207，新目录research/object_aware_retokenization_frozen_89557_20261207_v1。只发布代码/协议/验证/结果/日志压缩文件，禁止原权重、新权重、optimizer、数据或环境。PUBLISH.json的published和远端commit决定是否已同步；目前认证仍可能缺失，本地commit/bundle不等于已发布。

## 时间与解释边界

旧全模型3090训练约16.6秒/步、四组80–100小时的估计已不适用。当前只有两组新增小模块训练，且冻结原前端不保留参数反向图，预计更快，但实际GPU吞吐未知，不在提交时保证完成时刻。按新训练日志重新估时。

单seed、两帧Context，不能证明长程稳定性，也不使用32帧标准。R2/R3新增模块接受监督训练，R1没有新增模块；结论限于固定原模型上训练新表征机制的可行性，不等同完全无训练的算法对照。原历史L1变差的负结果保留，新的覆盖/质量也须完整报告。

按照/space/mawb/AGENTS.md，提交后只做一次有界接收核对，保存记录和Git准备后停止轮询，等待用户通知再检查。当前用户没有要求持续监控。
