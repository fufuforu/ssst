# U系列中文交接：Reconstruction-guided Object Understanding

提交时间：2026-12-08T09:54:44.201178+08:00。独立根`/space/mawb/reconstruction_guided_understanding_20261208_v1`。

## 当前作业与状态

唯一有效作业 **90046**：一个单节点8GPU流水线，资源范围A6000/3090/4090（用户追加授权），nice10000低优先级，不复制实验。四组在同一实际分配内运行，GPU型号/节点以后以收据为准。Retokenization90041和其他作业未修改、未取消、未抢占。

一次有界接收快照：
```
JOBID          PARTITION                     NAME    STATE       TIME               NODELIST(REASON)
             90046    a6000,3090,4090             UGO_pipeline  PENDING       0:00                         (None)
```

GPU门禁和正式训练尚未核实。只有CPU初始等价、生成/反向/监督映射、共同解冻范围、资产和离线LPIPS检查通过，不能把PENDING/RUNNING等同GPU成功。已停止轮询；依据/space/mawb/AGENTS.md“提交后只做一次有界状态核对”，等用户通知后再检查。

## 方法与公平边界

先读PROTOCOL_ZH.md、REFERENCES_ZH.md、EXPERIMENT.json、validation和cleanup收据。

从89557正式step4172加载；身份仅使用RIA **B0c** 最终head，全部冻结。不继承B1/B2/B3。U0-U3共同微调objects四层Decoder、ClassHead、Membership两投影和logit_scale；原SAM/superpoint初始化与其他理解适配冻结。所有重建/GS Decoder/相机深度/StreamVGGT/原OME/GroupEncoder冻结。U1 Query在分类和Membership之前读取历史Token，U2软回渲补全，U3由历史+当前支持生成至多16个额外Query；无历史回退原路径，不继承ID，原NMS/竞争/NEW保留。

训练历史也来自预测RGB-only场景，不把GT标签注入新模块。新增Query通过当前source provenance接受原A2 many-to-one监督，原系数不变，无新Loss。只使用2Context+2Novel、8337训练窗口、4epoch、8rankbatch8、seed42、4172步/组；正式1860窗口2Context+4Novel。RGB等冻结常数Loss不做无效反向，Novel/global mask与ID原Loss继续向理解提供梯度。单seed/两Context边界保留。

## 流水线

pipeline.sbatch：封存核验→8rank真实RGB gate（U0对原Model+B0c两帧精确重放、四组首帧无历史一致）→U0-U3分别三步梯度/冻结/新模块/回读/自由推理预检→verify_gate→逐组正式训练与评测→summarize→publish_snapshot。预检权重不作为正式起点。第一次实际GPU吞吐尚未知，不保证完成时刻。

每组run/U*/CHECKPOINT.json指向已提交恢复点，仅保存可训练Objects+ZeRO各rank optimizer/RNG。中断按step/epoch/offset恢复，不从头追加训练。完成需4172步、冻结摘要不变、8ranktrainable权重hash相同与最终文件hash。若工程失败，先保存现场定位，禁止修改已运行封存源码或因缺结果重复训练。

## 检查清单与结果

下一次检查原作业90046的sacct/日志、validation与run/evaluation下FAILED。RUNTIME_rank0..7、U0-U3的TRAIN_rank0..7、GPU_GATE_COMPLETE必须passed；各run/U*/COMPLETE与8rank收据、eval每组COMPLETE_rank0..7和1860逐窗记录必须齐全。每组输出Online/Final及Context/Novel/All6原PSNR/SSIM/LPIPS/mIoU/T-mIoU/T-SR，局部Mask/GT候选召回/分类/可靠Query、遗漏/碎片化/误合并、NEW P/R、时延/显存。

重点比较U1-U0、U2-U1、U3-U2的**当前帧局部理解**，不能只据ID变化或额外Query数量判成功。unknown、GT缺历史候选和生成候选独占召回分别记录。软回渲不是硬GT，预测几何误差仍可能伤害结果。原始trace与训练/评测JSONL保留。

最终results/SUMMARY.json、RESULTS_ZH.md、COMPLETE生成后，再独立审核覆盖/指标/冻结/参数变化，人工补充中文结论；代码生成报告不能直接当最终审核。资源切换可能影响相对89567绝对重放，以本轮U0为公平参照，不擅自放宽门禁。

## RIA清理与保留

已删除11211个明确无用文件；净逻辑释放3064627183字节（约2.85GiB），细节cleanup/RIA_CLEANUP.json逐文件记录。B1/B2/B3的最终head与逐窗预测删除；联合恢复点先完整导出B0c参数/optimizer/各rank RNG并回读验证后才删除。

B0c原件`/space/mawb/ria_20261207_retry1/checkpoints/B0c.pt`与新任务副本`reference/B0c.pt`均保留，SHA `7535af376f2678c0a6ba12eb795362f0fac9d0de9090b5d21bc5645793db51f2`；B0c独立恢复在原root/run/B0c_recovery。B0原89557模型及89567结果、B0/B0c预测、全部RIA诊断trace/逐窗JSON/报告/配置/必要验证/源码交接都保留。用途不明的缓存未删；不删除共享环境、数据和任何Retokenization文件。

## GitHub

独立分支research/reconstruction-guided-understanding-20261208，目录research/reconstruction_guided_understanding_20261208_v1。本次发布代码/协议/CPU验证/清理收据/提交交接，不发布未完成最终成绩。最终生成publication/staging后，用户检查时审核并用本机现有Git凭据同步结果，无需重复询问授权。服务器无push凭据，不向服务器复制凭据；不上传权重、optimizer、数据、环境或大量逐窗文件。

## 2026-12-08迁移105覆盖更新

原90046在hold/PENDING、0更新后取消。当前唯一目标为mawb@192.168.1.105的/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1，服务ugo-m105-20261208.service。迁移文件/窗口/资产/8卡CUDA/固定Renderer/CPU/LPIPS/实际数据加载均通过；完整U GPU门禁和正式训练尚未核实。先读105 HANDOFF_ZH.md与迁移收据，不重复提交本240目录。其他作业和Retokenization不变。

## 105迁移执行回退：覆盖上述有效目标

105迁移资产、数据、8卡CUDA/Renderer均通过，但三次后台/用户服务启动收到外部SIGTERM，Linger也未解决，均0正式更新。105副本/日志保留，Linger恢复no。当前唯一有效作业90092重新在本240目录排队，资源A6000/3090/4090单节点8卡；旧90046取消，不得恢复105旧服务或重复提交。详见MIGRATION_ROLLBACK_105.json。一次接收核对后停止轮询。

## 最新资源指令：90092仅等待3090/4090

用户要求移除A6000，已原地更新90092 Partition=3090,4090，仍单节点8卡，无指定节点、无重复提交。源封存脚本中的旧资源头不代表当前调度状态，后续重提必须显式覆盖为3090,4090。详见RESOURCE_CHANGE_90092.json。单次更新接收核对后停止轮询。
