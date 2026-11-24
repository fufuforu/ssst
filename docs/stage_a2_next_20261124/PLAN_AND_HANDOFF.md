# A2 后续：续训8epoch与1024维Anchor读取对照

分支：research/stage-a2-epoch8-anchor1024-20261124。运行根：experiments/stage_a2_next_20261124_v1。模型/训练/评测从原Stage A A2封存快照复用，未导入当前工作区其他既有模型修改；原训练、checkpoint、旧正式结果均保留。

## 用户授权与三条链

1. continue256_epoch8：完整继承已完成A2 4096×16的epoch4权重，包括重建与理解两分支，再训练4epoch/4172步，累计8epoch/8344步。源checkpoint SHA256为2eb83d98a12779bd763a99d632043f92f09c1d79c929cd8ad7211b90aba530fe。不是从1024Token扩容，预算仍65536GS。
2. anchor1024_fresh4：用户明确选择另起从头4epoch。原生重建decoder仍按A2原seed42/4096×16构造；理解分支另以1024维构造、对象Q读取anchor K/V，关闭对象对图像特征的cross-attention。没有加载训练过的重建/理解任务权重。与旧A2 fresh4作主要对照，不用epoch8组冒充等训练预算对照。
3. baseline256_fresh4：只读取原A2 epoch4权重补评理解；不训练，用于获得同一Novel4协议下的256维语义读取基线。原PSNR等历史正式数值保留，新完整评测用于对照。

## 续训配方

遵循docs/codex_handoff_InstTok_token4096_fresh4_continue4_submitted_20261105.md中的实际旧微调方案：固定LR1e-5，新建一次ZeRO AdamW，beta(.9,.95)、eps1e-8、矩阵WD.05、各分支独立clip_norm1，理解权重固定1，不重新warmup。源final权重有优化器审计、无Adam moments；虽原latest另有moments，本任务按历史微调方案不恢复它们，不声称精确延续旧优化轨迹。新增4172步期间同一Adam持续，模型累计计数8344，而新Adam计数4172。

原双分支都训练，VGGT/SAM及已完成几何预适配保持冻结；L_U不回传重建。理解只用Context2监督；重建Context2+Novel2训练。全局batch8、8卡各一窗；模型初始化seed42；数据排列沿原epoch_order，内部数据seed31415不改。续训数据epoch4–7，新fresh对照epoch0–3，均4×1043=4172更新。训练图像256×256，已验证快照数据/SAM缓存沿用。

## 1024维对照的具体含义

对象query、超点理解特征、semantic memory、mask embedder、GS子特征与分类头输入均为1024维。query数量仍按原Context超点动态生成（上限512），不是1024个query。重建原生token宽度仍2048，经原native_to_baseline投影到1024再由对象query以8头内容注意力读取；同时保留几何bias及中心/尺度更新。

原256组的anchor内容注意力关闭、R仅由几何softmax提供，对象query通过image_attention读取图像语义。新组关闭对象image_attention、开启anchor_attention。高分辨率Context语义特征仍用于最终GS掩码读出，不声称完全移除图像语义输入。

重建SP初始化器/pool仍256维，从原冻结VGGT采样特征独立计算；不因理解加宽而变成1024维。新的理解GFM点特征1024维只用于理解，点云几何、SAM区域与anchor选择规则不变。代码在替换理解模块前后检查重建参数storage/version不变，并通过独立RNG作用域保留原生重建初始化。新理解模块使用独立seed20261124；从原ZERO任务checkpoint继承的仅是旧初始化流程，其宽度不兼容理解模块全部重新创建，无训练任务权重迁移。

这是“宽度+读取来源”联合对照，不是纯维度消融。训练参数量、显存、步时会变化，须据实报告。原理解损失、支持匹配、Context NMS、SH1与物理单位/相机协议不变。

## 工程与统计门禁

针对性CPU测试：Q输出随anchor改变、不随传入image token改变；detach阻断到raw重建token的梯度；1024维子GS读出保持16children和动态query数；实际生产trainer变换/累计epoch；独立Novel4文件选择及正式分割评分开关。CPU读取实际source checkpoint，核对进度、数据manifest和4096×2048 token表；原ZERO源要求epoch0和空Adam。按原epoch_order验证每组全部4172个global batch。

每个新训练组先8卡5-offset真GPU冒烟，再独立重新加载源权重做32步pilot，pilot gate通过后再从源权重开始正式4172步，不复用任何工程探针权重。GPU检查真实理解宽度/anchor注意力形状与原SP256、GT相机协议、完整参数继承/初始化、梯度隔离、有限梯度、8rank一致性及冻结参数。所有工程源/脚本/config用SOURCE_SHA256SUMS封存；source checkpoint启动再核SHA。

CPU测试不代替完整GPU模型验证。提交后RUNNING仅表示调度状态，未核实GPU首步或冒烟通过。失败保留日志和部分产物，不覆盖原目录，不自动重试。

## 评测与结果路径

各组：B1/siu3r/RESULTS.json、FORMAL_COMPLETE.json、reports/RESULTS.md、UNDERSTANDING_RESULTS.json、UNDERSTANDING_COMPARISON.json、PER_VIEW_RESULTS.csv及PAIRED_CONFIDENCE_INTERVALS.json。两组相对旧A2 fresh4做同房间重建差值，按物理房间Bootstrap；理解官方全数据指标单列，不编造房间CI。

每组1860窗口/312扫描，Context2和Novel4明确分开。新导出单独计算Novel4的实例置信分数和packed segmentation，绝不复制Target6置信度来代替。Novel评测启用官方SIU3R的重建+Context2/Novel4分割：PSNR/SSIM/LPIPS、对齐Depth、mIoU/PQ/mAP；Context RGB/depth另单列。baseline256补做相同理解评测，报告依赖baseline评分成功。

TensorBoard事件保存在每组B1/tensorboard；续训训练步4173–8344，新fresh1–4172，正式评测写对应累计epoch标签。没有改动旧TensorBoard服务或原训练曲线。

## 资源及后续核对

续训8GPU，可用3090/4090/A6000，240G内存。1024宽度新组8GPU A6000/48GB卡，300G内存；新组导出4GPU A6000，其他导出4GPU可用分区；评分1GPU，汇总CPU。大宽度显存尚待实际GPU冒烟，未偷偷降低宽度/分辨率/GS数量。

提交收据见SUBMITTED.json；每组smoke→train（含pilot）→export→score→report，基线只有export→score→report。96h训练上限不是ETA；旧A2同预算8卡3090完成约17小时，新宽度无实测步时，排队和评测另计。

遵守/space/mawb/AGENTS.md：提交后只做一次接收状态核对即结束，不等待首步/冒烟/训练完成；用户通知后再检查作业与完成收据。已有旧任务未更改，不重复提交。

## 实际提交（2026-11-24，源实现提交ca82071）

```json
{
  "time": "2026-11-24T10:53:52.619265+08:00",
  "status": "ACCEPTED_GPU_UNVERIFIED",
  "jobs": {
    "baseline256_fresh4": {
      "export": "87342",
      "score": "87343",
      "report": "87344"
    },
    "continue256_epoch8": {
      "smoke": "87345",
      "train": "87346",
      "export": "87347",
      "score": "87348",
      "report": "87349"
    },
    "anchor1024_fresh4": {
      "smoke": "87350",
      "train": "87351",
      "export": "87352",
      "score": "87353",
      "report": "87354"
    }
  },
  "resources": {
    "continue_train": "8GPU 3090/4090/A6000;240G;batch8",
    "anchor1024_train": "8GPU A6000;300G;batch8",
    "export": "4GPU; wide arm A6000; otherwise3090/4090/A6000",
    "score": "1GPU full official reconstruction + Context2/Novel4 segmentation",
    "report": "CPU"
  },
  "polling_stopped": true,
  "old_tasks_modified": false,
  "baseline_training_repeated": false,
  "single_scheduler_check": [
    "87354|A2N_anchor1024_fresh4_report|PENDING|3090,4090,a6000||N/A|(Dependency)",
    "87353|A2N_anchor1024_fresh4_score|PENDING|3090,4090,a6000||gres/gpu:1|(Dependency)",
    "87349|A2N_continue256_epoch8_report|PENDING|3090,4090,a6000||N/A|(Dependency)",
    "87348|A2N_continue256_epoch8_score|PENDING|3090,4090,a6000||gres/gpu:1|(Dependency)",
    "87347|A2N_continue256_epoch8_export|PENDING|3090,4090,a6000||gres/gpu:4|(Dependency)",
    "87346|A2N_continue256_epoch8_train|PENDING|3090,4090,a6000||gres/gpu:8|(Dependency)",
    "87345|A2N_continue256_epoch8_smoke|PENDING|3090,4090,a6000||gres/gpu:8|(None)",
    "87344|A2N_baseline256_fresh4_report|PENDING|3090,4090,a6000||N/A|(Dependency)",
    "87343|A2N_baseline256_fresh4_score|PENDING|3090,4090,a6000||gres/gpu:1|(Dependency)",
    "87342|A2N_baseline256_fresh4_export|PENDING|3090,4090,a6000||gres/gpu:4|(None)",
    "87352|A2N_anchor1024_fresh4_export|PENDING|a6000||gres/gpu:4|(Dependency)",
    "87351|A2N_anchor1024_fresh4_train|PENDING|a6000||gres/gpu:8|(Dependency)",
    "87350|A2N_anchor1024_fresh4_smoke|PENDING|a6000||gres/gpu:8|(None)"
  ]
}
```

唯一核对时全部PENDING、节点未分配，GPU冒烟/前向/反向尚未核实。87345–87349为续训组；87350–87354为从头1024维anchor读取组；87342–87344只补评旧256维共同基线。已停止轮询，等用户通知后再检查，不重复提交。Slurm test-only的预计开始时间不稳定，不作为ETA。

## 用户更新GPU范围（取代前述A6000限定）

1024维组87350冒烟、87351训练、87352导出已在原作业上改为Partition=3090,4090,a6000；保持8/8/4卡、原依赖和模型/优化器，未新增或重复提交作业。修改前脚本与SHA清单已归档，运行脚本仅SBATCH分区注释改变，执行体逐字相同；新清单已校验。87353/87354本来已允许上述分区。

唯一核对时87350已在3dimage-13、8卡3090上RUNNING；87351/87352等待后续调度。GPU冒烟是否成功未核实，24GB完整前后向/峰值显存仍待门禁，不能用RUNNING代替成功。资源修改收据见RESOURCE_BROADENING_20261124.json。已停止轮询，等用户通知后检查。

## 87350失败核对（取代上方RUNNING状态）

87350在3dimage-13的8卡3090上FAILED/1:0，耗时8分18秒。首个前向在wide.py的65536×1024 GS特征融合处发生CUDA OOM，申请256MiB时剩余220.69MiB；这不是完整反向显存峰值。87351–87354因依赖失败取消，正式4epoch训练未启动。没有重提作业或更改模型。需要24GB实现的显存优化及重新冒烟，或者另行资源调整；不能将同为24GB的4090视为已验证可用。详细见ANCHOR1024_FAILURE_87350.json。

## 1024维组已迁移A6000四卡新链

87350 OOM及87351–87354取消后，用户授权改用15节点A6000。独立目录experiments/stage_a2_anchor1024_a6000_node15_20261124_v2；4GPU累积2/global8，模型/数据/损失保持；新作业87362→87363→87364→87365→87366，接收时全部PENDING、GPU未验证。旧基线及256续训链未更改。详见新目录PLAN_AND_HANDOFF.md。已停止轮询。
