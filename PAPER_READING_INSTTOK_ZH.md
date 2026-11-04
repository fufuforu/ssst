# 当前 InstTok pipeline：论文阅读入口

本分支供阅读当前方法代码和核对论文表述。它取自实际实验的封存源码，不是主工作区尚未提交的旧版本。请先读本文，再按路径读代码；仓库中保留的早期实验模块不代表当前方法启用的功能。

证据截止 **2026-11-04 11:49（Asia/Shanghai）**；上传时没有再次查询调度器。运行/排队状态是该时刻快照，不能当作实时状态。当前方法尚未选定最终实验组。

## 1. 先读哪些文件

|阅读目的|文件|
|---|---|
|数据流、实验差异、已完成证据|本文、`paper_records/instok_20261104/SOURCE_INDEX.json`|
|适配Omega及Stage A辅助重建|`tokengs/models/instok_metric_omega.py`、`scripts/train_instok_preadapt.py`|
|适配后的主模型、几何有效性|`tokengs/models/qp_anchor_instok_adapt.py`、`scripts/instok_numeric_stability.py`|
|RGB+K生成与GT仅用于渲染的边界|`tokengs/models/qp_anchor_unposed_gt.py`、`scripts/unposed_gt_protocol.py`|
|重建与理解整体数据流|`tokengs/models/qp_anchor_joint4.py`，重点`AnchorBaselineCore.forward`|
|重建查询初始化和位置约束|`native_scannet/anchor_geometry.py`及其调用的重建模型|
|理解query的实际注意力行为|`tokengs/models/olda4_initialization_ablation.py`的`OldA4GeometricObjectLayer`、`tokengs/models/dynamic_panoptic_controller.py`|
|注意力基础模块、语义读出|`tokengs/models/object_locus_panoptic_v1_controller.py`、`tokengs/models/object_locus_dual_stream_v1.py`|
|理解query初始化|`tokengs/models/unified_superpoints.py`、`tokengs/models/unified_query_v1.py`|
|只扩token的模型、续训、初始化|`tokengs/models/instok_tokenonly.py`、`scripts/instok_tokenonly_support.py`、`scripts/train_instok_tokenonly_continue.py`|
|只扩token从零训练|`scripts/train_instok_tokenonly_fresh.py`；执行时八卡版本见`token_fresh/source_overrides`|
|训练4视角、测试2视角的独立模型|`tokengs/models/instok_train4_eval2.py`、`scripts/train_instok_train4_eval2.py`；999修复源码见`D_fresh999/source_overrides`|
|全局batch保持8的梯度累积|`scripts/factorial_accumulation.py`|
|导出与官方评分调用|`scripts/instok_tokenonly_pipeline.py`、`scripts/export_instok_tokenonly.py`、`scripts/score_dual_stream_v1.py`、`scripts/invoke_siu3r_official_evaluator.py`|
|实际SH1渲染|`tokengs/rendering/sh1.py`|
|SAM固定输入及完整性检查|`scripts/canonical_sam_cache.py`、`scripts/canonical_sam_integrity.py`|

## 2. 当前方法数据流

输入是声明的Context RGB和已知内参K。Omega根据RGB+K预测深度、位姿与特征，位姿置于第一Context坐标系；生成接口不接受GT外参、GT深度或Target RGB。GT相机只在监督/正式评测的渲染阶段使用。固定单位桥接是实现的一部分，不是逐场景用GT拟合尺度。

```mermaid
flowchart TD
    I[Context RGB + known K] --> O[适配后冻结的 Omega]
    I --> S[冻结 SAM / 固定 mask 输入]
    O --> R[重建分支：GS tokens 与 Anchor 几何]
    O --> F[理解图像 memory：Omega 特征 + RGB 局部分支]
    O --> Q[超点理解 query 初始化]
    S --> Q
    F --> A[图像交叉注意力]
    Q --> A
    A --> U[理解 query 自注意力 + FFN]
    R --> G[截断梯度的几何与中间重建特征]
    G --> M[GS语义特征与mask读出]
    U --> M
    R --> RGB[RGB重建渲染]
    M --> SEG[语义/实例渲染]
```

图中省略逐层循环与坐标变换，具体张量计算以代码为准。理解几何状态的中心/尺度还读取重建几何；图中没有“重建token特征通过交叉注意力更新理解query”的箭头，因为当前路径被关闭。

### Stage A与Stage B必须分别描述

Stage A：3epoch、3129更新、globalbatch8。通过RGB渲染损失MSE+0.05LPIPS适配Omega及辅助像素对齐GS头；已知K的Linear4→1024条件加到DINO patch输出。辅助头随后丢弃，适配Omega冻结后用于Stage B。置信度投影冻结，训练参数具体范围见`train_instok_preadapt.py`，不要把整个Omega笼统写成“所有参数都训练”。

Stage B：训练当前重建与理解任务模块。原基线1024 GS tokens，每个token生成64个SH1 GS；扩展实验4096 tokens，即262144个GS。理解query数由超点数决定，不等于4096；“增加token数”指重建GS token数量。Stage A的3epoch不能混入Stage B所称的4epoch或累计8epoch。

### 关键核实：理解query到底读了什么

`AnchorBaselineCore`把panoptic各层替换为`OldA4GeometricObjectLayer`，并删除`anchor_attention`。

- 重建L6/8/10/12 token会被捕获并`detach`，但`OldA4GeometricObjectLayer._read_anchor(q,a,bias)`返回零特征增量，以及纯几何`softmax(bias)`权重。
- 所以当前query的**内容更新**是图像交叉注意力、query之间的自注意力、FFN；图像memory来自冻结Omega特征和理解分支RGB局部网络。没有把重建token混入query自注意力序列。
- 重建几何影响理解几何状态的中心/尺度更新；后续GS语义特征、mask点积读出和渲染使用重建特征/几何。因此不能说“理解完全不用重建信息”，也不能说“query以重建token为K/V进行跨分支注意力融合”。
- 理解损失对重建token、几何及GS的相关路径截断梯度；当前没有理解反哺重建的有效双向更新。`joint_delta`等历史通用接口存在不代表启用：当前调用exposure=0，且未把其返回值写回重建生成。

### 当前未启用的东西

质量/IoU校准头、语言头、额外scene scale head均关闭。历史C8_Cal的质量头结果属于其他模型/相机协议，不能当成当前InstTok结果，也不能把其收益加入当前表格。用户方向是先比较重建，再单独训练适配当前主模型的质量头。

## 3. 五组实验与源码版本

|组别|Stage B初始化|GS tokens|训练Context / 正式输入Context|Stage B预算|superpoint上限|训练作业|
|---|---|---:|---|---|---:|---:|
|适配基线|原ZERO理解参数与fresh重建初始化|1024|2 / 2|4epoch，4172更新|512|74460|
|D续训|基线epoch4最终权重，扩两张token表|4096|4 / 2|再4epoch，累计8|999|74571|
|D从零999|同基线ZERO来源；显式允许上限变化|4096|4 / 2|4epoch，4172更新|999|75234|
|只扩token从零|同基线ZERO来源，保持其他初始化随机数顺序|4096|2 / 2|4epoch，4172更新|512|75081|
|只扩token续训|基线epoch4最终权重，扩两张token表|4096|2 / 2|再4epoch，累计8|512|75394|

训练2Context组重建监督为2Context+2Novel；训练4Context组为4Context+2Novel。理解监督使用相应训练Context。续训固定LR1e-5，fresh使用原训练调度；都要看对应configuration.json，不能把fresh与续训的调度混写。

当前根目录源码精确镜像最近提交的四卡A6000续训执行源码9faae42200625b0ec5f1ada572b652de3171a95f。该模型与已完成token-only fresh共享方法实现，但两者启动卡数不同：fresh执行8卡累积1，当前续训执行4卡累积2，globalbatch均8。根目录启动脚本的4卡设置专为continue；**不要拿它直接复现八卡fresh**，应恢复对应variant。

各组`SOURCE_IDENTITY.json`记录实际执行commit、完整文件SHA、相对根源码的`source_overrides`及需删除文件。重建某组源码时，复制根源码到独立目录、覆盖对应`source_overrides`、删除`delete_from_primary`所列文件，然后按完整SHA清单校验。不要修改正在运行的封存目录。运行配置仍包含原集群绝对路径和外部模型依赖；这是代码/证据发布，不是自带权重、数据或CUDA扩展的即开即跑容器。

## 4. 可使用的正式结果

证据：`paper_records/instok_20261104/baseline/adapted/RESULTS.json`及`token_fresh/fresh/RESULTS.json`，对应FORMAL_COMPLETE和SUMMARY_COMPLETE均PASSED。1860窗口、312场景，生成仅输入原2Context。主指标Target6包含2个输入视角和4个Novel视角，Novel4另外报告；不要把Target6误写为“全是新视角”。

|指标|1024token适配基线|4096token从零|
|---|---:|---:|
|Target6 PSNR ↑|23.900924|24.472244|
|Target6 SSIM ↑|0.766098|0.784456|
|Target6 LPIPS ↓|0.306406|0.283493|
|Target6 AbsRel ↓|0.056223|0.055289|
|Target6 RMSE ↓|0.164963|0.163325|
|Novel4 PSNR ↑|23.670609|24.187608|
|Novel4 SSIM ↑|0.762427|0.779712|
|Novel4 LPIPS ↓|0.311434|0.289675|
|Context mIoU|58.236803|58.445642|
|Context PQ|68.555440|68.869844|
|Context mAP|26.010951|26.321089|
|Target mIoU|58.059914|58.273090|
|Target PQ|66.682157|67.124056|
|Target mAP|24.736927|24.873762|

其余三组截至11:49无新的正式评分：D续训训练91.1%，D从零999训练23.6%，四卡A6000续训仍等前置冒烟资源。不能填入推测指标，不能根据训练PSNR代替正式评测；这些状态只是历史快照。

使用固定SIU3R commit 8ea80166be76854f938e90521f1a5b688b755c87的官方评估调用；深度按官方逐帧scale+shift拟合，不是未对齐的绝对metric-depth误差。当前渲染使用SH1 gsplat full pixel-K、黑背景、0.1–100m近远裁剪；SIU3R的FoV rasterizer并非逐像素相同。尚无同一GS双渲染器配对实测，不能把差距归因为renderer，不能声称本结果已经超过SIU3R。

## 5. 论文撰写边界

请区分：代码证明的结构、完成收据证明的实验事实、尚待验证的研究假设。方法名中的InstTok指当前受InstTok3D启发的适配流程，不自动意味着复现其全部官方结构。保留QuerySplat、Omega/VGGT、SAM、LocusGS等上游归属与许可证；引用要另查正式文献，不能编造作者、年份或结果。

不要把历史GT-Context外参参与生成的实验，与当前RGB+K、GT仅用于render的实验合表比较。不要将冻结backbone写成Stage B端到端联合训练Omega，不要宣称双向交互、重建token交叉注意力融合、质量头或语言能力已经验证。当前有同协议证据支持的是：4epoch fresh对照中，把重建token从1024增至4096后，重建与理解指标均有改善。

可直接给另一对话的指令见根目录`PAPER_PROMPT_ZH.md`。

## 源码校验与恢复命令

README增加了论文导航；原始README保存在`paper_records/instok_20261104/source_base`，模型/训练源码未改。可在不安装CUDA、模型权重或数据的情况下核对全部六个源码版本：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch paper/instok-metric-pipeline-20261104 --single-branch https://github.com/fufuforu/ssst.git
cd ssst
python3 paper_records/instok_20261104/verify_source_variants.py
# 可选：恢复实际已完成的token-only fresh执行源码到新目录
python3 paper_records/instok_20261104/verify_source_variants.py --variant token_fresh --destination ../instok_token_fresh_exact
```

Stage A的实际执行版本、配置及3129步完成收据另见`paper_records/instok_20261104/StageA`。不要把根目录四卡continue启动脚本用于八卡fresh复现。
