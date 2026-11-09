# 近期InstTok实验：给网页GPT的源码阅读入口（2026-11-09）

请先读本文、[实验与源码版本索引](paper_records/instok_20261109/SOURCE_INDEX.json)、[交接文档](CODEX_HANDOFF_20261109_ZH.md)。这是近期实验的独立发布分支；根源码保留11月4日已发布的a组执行版本，近期不同实现通过下方逐版本源码覆盖文件展示。不要用默认main或根目录某一个类代表所有实验。

本发布供源码讨论与证据核对。配置保留本集群路径，训练权重、数据、CUDA二进制未上传；不宣称下载后可以直接训练。每个variant的SOURCE_IDENTITY.json声明实际执行commit、代码文件SHA256、差异覆盖和省略的二进制依赖。执行commit是本地运行快照身份，不保证存在同SHA的GitHub commit；GitHub引用请使用本分支的发布commit。

## 1. 实验对应表

| ID | 实验 | Token/训练输入/预算 | 源码版本 |
|---|---|---|---|
| baseline1024 | Full Model：InstTok适配基线 | 1024，2view，4epoch | f82acb3 |
| fresh4096 | 只增加token，从零 | 4096，2view，4epoch | 797527f |
| a_continue | a：基线后增加token | 1024×4epoch→4096×4epoch，总8epoch，2view | 9faae42 |
| b_continue | b：4096从零后续训 | 4096×4epoch→4096×4epoch，总8epoch，2view | aa19bb2 |
| D_fresh4 | 增加token和视角，从零 | 4096，4view，4epoch；SP999；旧正式评测输入2view | 4635aa1 |
| D_warm8 | 基线微调+token和视角 | 1024/2view基线4epoch→4096/4view再4epoch | 82233c5 |
| D_fresh8 | D从零4epoch续训至8epoch | 4096/4view，再4epoch；4view评测 | 114d5cb |
| ablations1024 | 六项受控结构/特征消融 | 1024，2view，4epoch，和适配基线对照 | 5a82359 |
| SH4_FoV | a前半阶段渲染对照重训 | 1024，2view，4epoch，配置SH4+官方FoV | f4bede2 |
| a_quality | a8冻结后训练Token+GS质量头 | 冻结4096/2view主模型，独立小头 | 7f5841c |

完整配置在`paper_records/instok_20261109/variants/<ID>/configuration.json`（六项消融分别在`experiments/<mode>/configuration.json`）；不能用epoch8名称推断是否从基线微调或从零续训。当前公开代码有10个执行版本、16条实验索引项。

## 2. 按执行版本阅读源文件

下面链接先落到该版本真实差异文件；未变的依赖仍从仓库根目录读取。恢复单个完整代码文件子集时运行：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch paper/instok-experiments-20261109 https://github.com/fufuforu/ssst.git
cd ssst
python3 paper_records/instok_20261109/verify_sources.py
python3 paper_records/instok_20261109/verify_sources.py --variant ablations1024 --destination /tmp/instok_ablation_source
```

脚本只用标准库，不需要GPU；只恢复清单中的源码、配置与许可文件，不恢复已声明的checkpoint/图像/CUDA二进制依赖。代码读取顺序：

- [适配基线模型](tokengs/models/qp_anchor_instok_adapt.py)（`baseline1024`）
- [几何预适配/冻结MetricOmega](paper_records/instok_20261109/variants/baseline1024/source_overrides/tokengs/models/instok_metric_omega.py)（`baseline1024`）
- [RGB+K生成和GT相机渲染边界](paper_records/instok_20261109/variants/baseline1024/source_overrides/tokengs/models/qp_anchor_unposed_gt.py)（`baseline1024`）
- [1024→4096模型构造及前缀保留](tokengs/models/instok_tokenonly.py)（`a_continue`）
- [a组续训状态装载](scripts/train_instok_tokenonly_continue.py)（`a_continue`）
- [b组4096→4096续训装载](paper_records/instok_20261109/variants/b_continue/source_overrides/scripts/instok_tokenonly_epoch8_support.py)（`b_continue`）
- [D从零4view模型](tokengs/models/instok_train4_eval2.py)（`D_fresh4`）
- [D从零续训4→8装载](paper_records/instok_20261109/variants/D_fresh8/source_overrides/scripts/instok_Dfresh_epoch8_support.py)（`D_fresh8`）
- [六项消融模型及真实干预](paper_records/instok_20261109/variants/ablations1024/source_overrides/tokengs/models/paper_baseline_ablation.py)（`ablations1024`）
- [消融训练入口](paper_records/instok_20261109/variants/ablations1024/source_overrides/scripts/train_paper_baseline_ablation.py)（`ablations1024`）
- [消融导出入口](paper_records/instok_20261109/variants/ablations1024/source_overrides/scripts/export_paper_baseline_ablation.py)（`ablations1024`）
- [论文表格与NVS统计口径](paper_records/instok_20261109/variants/ablations1024/source_overrides/scripts/paper_ablation_tables.py)（`ablations1024`）
- [SH4+FoV模型](paper_records/instok_20261109/variants/SH4_FoV/source_overrides/tokengs/models/instok_shfov.py)（`SH4_FoV`）
- [官方FoV RGB/深度适配](paper_records/instok_20261109/variants/SH4_FoV/source_overrides/tokengs/rendering/official_fov.py)（`SH4_FoV`）
- [GT-free GS32特征和质量头](paper_records/instok_20261109/variants/a_quality/source_overrides/scripts/gs_quality_core.py)（`a_quality`）
- [质量头拟合配方](paper_records/instok_20261109/variants/a_quality/source_overrides/scripts/fit_gs_quality.py)（`a_quality`）
- [可部署质量头推理](paper_records/instok_20261109/variants/a_quality/source_overrides/scripts/instok_quality_inference.py)（`a_quality`）

此外，StageA的已发布封存源码与配置保留在[旧StageA记录](paper_records/instok_20261104/StageA)，原生重建实际代码在`third_party/native_querysplat/scripts/models/`，适配桥在`native_scannet/`。历史目录名不代表当前启用的功能。

## 3. 六项消融究竟改什么

全部基于1024token、2Context、4epoch、4172更新、globalbatch8、4GPU累积2，与原适配基线Full Model对照。它们不是a8+质量头的消融。实际参数分组、冻结项与断言请读`PaperAblationModel`及训练入口。

| mode | 实际干预 | 必须保留的限定 |
|---|---|---|
| no_preadaptation | 跳过StageA，使用官方预训练Omega和零初始化K conditioner并冻结 | 没有删掉全部预训练，也没有改成完全从零几何网络 |
| no_geometric_anchor | 原生可学习GS token和绝对XYZ输出，移除场景FPS锚点内容/视觉初始化及局部坐标参数化 | 同时改变坐标参数化，不能声称只删一条特征 |
| no_superpoint_query | 学习的512×256查询表按同场景查询数截取，使用场景级中心/半径初始化 | 保留原source-superpoint匹配监督与查询数量，不是删除superpoint全部用途 |
| anchor_membership | 先对每个anchor的64个已构造子GS特征均值池化，再预测并广播membership | GS数量和前面的特征构造保留 |
| no_semantic_lifting | 移除2D投影语义证据与gate，保留child及.1 W_res(child).tanh | 不是删除全部图像特征或理解分支 |
| no_local_descriptor | 移除child几何/index MLP residual，广播anchor特征到64个child | 保留lift、gate和原W_res路径 |

`w/o Gradient Isolation`没有加入当前六项新受控实验，不得把历史候选当作它的正式同配方结果。六项定义见[ABLATION_PLAN.json](paper_records/instok_20261109/ABLATION_PLAN.json)。

## 4. 生成条件与梯度事实

StageA适配冻结几何的来源，StageB冻结适配后的Omega/SAM并训练任务部分。正式生成只读Context RGB和已知Context K；GT外参用于生成之后的渲染监督/评测，Target RGB、GT深度、GT外参不作为场景生成条件。固定.15单位/米、首Context坐标、黑背景、物理near .1m/far100m；不要写成GT基线拟合。

1024或4096是重建anchor/token数量；每个anchor产生64个GS，分别65536和262144个GS。物体理解query数量按场景变化，不能写成4096个物体query。常规颜色为SH1，Gaussians共有23维属性。

请实际追踪`OldA4GeometricObjectLayer._read_anchor`、image-memory CA、自注意力、几何状态更新和mask读出；当前重建token→理解query的那条anchor cross-attention返回零特征增量，不能据历史类名写成双向互惠注意力。重建特征仍参与语义读出；理解loss路径detach重建状态/几何，分支独立裁剪梯度，不反哺重建。六项新消融均保留梯度隔离。

## 5. SH4/FoV、质量头与4view评测

- [SH4+FoV协议](paper_records/instok_20261109/variants/SH4_FoV/PROTOCOL.md)：用户选择严格官方现状，颜色每通道输出25系数，但当前官方CUDA只计算前16个，即有效SH3；不补实现真正SH4。该25系数版训练从头适配，不能在SH1权重推理时直接切到25系数。RGB/深度用官方FoV，语义特征和掩码仍保留full-K。编译二进制省略并记录SHA；发布的Python适配和审计不能替代对该CUDA二进制的独立复核。
- [无需重训FoV对照](paper_records/instok_20261109/evaluation_and_quality/a_SH1_FoV)：固定a8权重、SH1、相机与帧，只换RGB/深度光栅化路径，语义预测固定。正式Target6 PSNR由配对full-K24.759616变为FoV24.400340；Novel4由24.460207变为24.129230。不能将差异全部归因主点，也不能推断SH4重训必好或必坏。
- [a质量头配方与工作流](paper_records/instok_20261109/evaluation_and_quality/a_quality)：冻结a8，Token256+GS32→74753参数小头；class-agnostic Context最大二值IoU监督，AdamW .001/.0001、batch1024、clip1、seed31415、max100/patience12，head-dev MSE选模，固定gamma .25。1072训练场景/119 head-dev场景；head-dev被骨干训练见过，正式312场景不用于选模。GS32不接受GT几何/标签，target标签走当前a原有GT相机渲染路径；这与历史Baseline8 Context相机路径的具体适配应明确。
- [D四视角原始评测](paper_records/instok_20261109/evaluation_and_quality/D_eval4)和[修复后的D8评测](paper_records/instok_20261109/evaluation_and_quality/D8_eval4_repaired)：4个Context+4个Novel共Target8，配置内历史arm名fresh4不表示当前8epoch权重仍是4epoch。D8修复只改变协议文件定位，所有评分数学操作AST等价；A6000替换后的有效分片为80731_0和80721_1/2/3。

## 6. 11项指标与已完成证据

完整顺序：AbsRel↓、RMSE↓、PSNR↑、SSIM↑、LPIPS↓、Context mIoU↑、Context mAP↑、Context PQ↑、Target mIoU↑、Target mAP↑、Target PQ↑。理解项以百分数展示。

原2view正式统计Target6=Context2+Novel4；custom4view统计Target8=Context4+Novel4，不能把两个总均值跨协议排名。另保存纯Novel4重建结果。自动生成的论文消融表专门使用Depth=Target6、NVS=Novel4，和全部Target6的旧汇报表是两种明确标注的NVS口径，不能混填。

[完整已有结果CSV](paper_records/instok_20261109/all_jobs_completed_metrics_20261108_2224.csv)、[近期完整11项CSV](paper_records/instok_20261109/SIU3R_11metrics_report_20261109.csv)、[最新状态快照](paper_records/instok_20261109/all_jobs_status_20261109_0814.md)。SIU3R官方2view实测PSNR25.958373、Novel4 PSNR25.397017、LPIPS .190943，不是照抄论文LPIPS .1841。深度评分含官方逐帧scale+shift，不能单凭深度指标证明绝对米制尺度。

截至本次证据快照，Anchor-level Membership及a SH1 FoV对照已完成；SH4+FoV、a质量头仍在评分；其余新消融仍训练/导出。状态不是实时监控，不因有作业号就宣布正式完成，也不要用冒烟训练PSNR代替正式指标。

LSM已有Context文本mIoU18.5473869%，564表达/141场景；不等于完整复现论文19.25%。当前a质量头不是语言头，不能由其结果推断文本指代能力；Novel语言任务未对齐。旧语言诊断未纳入这10个源码variant的完整还原范围。

## 7. 如何同网页GPT讨论

复制[PAPER_PROMPT_ZH.md](PAPER_PROMPT_ZH.md)，并提供本分支或固定发布commit。要求先核对实际文件、源码版本、调用链、指标范围，再讨论方法与论文。不足以证明的声明要明确保留为假设，不虚构引用、收益、已完成任务或SOTA结论。
