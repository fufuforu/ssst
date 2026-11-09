# 新对话交接：InstTok近期全部实验、评测修复与GitHub源码（2026-11-09）

工作区 `/space/mawb/ssst_vggt_overfit_diagnostics_v1`。先读 `/space/mawb/AGENTS.md`。本交接的全局作业证据截至 **11月9日08:14北京时间**，另包含之后用户要求的D四视角评测修复与A6000资源调整。不是实时状态；接手时根据用户需求做一次有界状态核验，不要按本文件的旧RUNNING/PENDING直接重提。

## 1. 用户的当前要求与执行约束

- 本轮用户要求：写交接文档，让新对话继续；把近期实验真实源码/配置同步到GitHub，方便网页GPT讨论，包括适配基线、4096token、续训和各消融。已明确授权发布代码，GitHub发布事实以本地`docs/instok_recent_github_publication_20261109.json`为准。
- 讨论/汇报指标须完整列SIU3R的11项：AbsRel、RMSE、PSNR、SSIM、LPIPS、Context mIoU/mAP/PQ、Target mIoU/mAP/PQ。理解项乘100。必须注明2view/4view及Target6/Target8/Novel4，不能只报PSNR或混用范围。
- 一般可用全部3090（node11/12/13）和4090（node14/17/18）；用户最新特别指定**D四视角4096token评测用A6000**（node15/16/20/21）。六项消融保持每项单节点4GPU、累积2/globalbatch8，不再等8卡。
- 提交前实现与必要CPU校验、独立快照完成；提交后只做一次有界接收核对，记录作业号、资源/状态，停止轮询，等用户再通知检查。RUNNING不等于真实前反向/更新已通过。不得后台监控、循环squeue/sacct、等待GPU进展。
- 不得擅自发Slack/email；不主动派子agent。不要反复问已授权事项。
- 曾授权旧实验清理范围：旧权重和大评测产物，保留代码、配置、指标、日志，保护当前源码/权重/缓存依赖。不是本轮要求，不再自动清理。
- 主工作区有大量旧未提交改动，已保留。本轮GitHub发布在独立目录 `/space/mawb/ssst_instok_experiments_github_20261109`，不要为发布reset主工作区或改运行中的封存代码。

## 2. 接手后优先检查的链路

### D从零4epoch续训至8epoch，4view评测（最重要：作业号已替换）

训练源：`experiments/qpanchor1_instok_Dfresh4096_continue4_eval4_20261106_v1/continue`。
77158训练已成功完成，本次新增4172更新，累计8epoch8344更新；4096token、4Context训练，max_superpoints999。最终权重：
`.../continue/train/checkpoint_final_live.pt`，SHA256 **a03413602f2d9325bd49e5fdd33e51cd5c655e0d5f20ca3ba6be42b70366aa5a**。
本地执行源码commit **114d5cb41df96c2c54cb709ded10f297a43d85eb**。

原77160评测冒烟已成功生成3个窗口且做了评分计算，但scorer从`eval/fresh4/PROTOCOL_AUDIT.json`取协议，真实文件在`eval/PROTOCOL_AUDIT.json`，FileNotFoundError；77161–77164因依赖被取消。训练有效，**不能重训**。

用户明确要求修复提交后，新独立目录：`experiments/instok_Dfresh8_eval4_pathfix_20261109_v1`。
scorer只改为按`Path(__file__).resolve().parent`定位协议文件；归一化该表达式后的评分AST与原版一致。复用独立复制的3个冻结预测，非硬链接；原失败目录保留。CPU预检验证源权重及依赖SHA、累计epoch/步数、3窗口8帧、Novel4/原Target6筛选计数、1860窗口312场景四分片精确覆盖。

第一次重提：80720冒烟评分 → 80721四分片 → 80722合并 → 80723评分 → 80724汇总。用户随后要求A6000，切换时80721_0已在3090启动，80721_1/2/3成功转到A6000并启动；Slurm禁止手工requeue，因此**只取消80721_0，替换为80731_0**，其余3个A6000分片保留。

当前有效链：
- 80720：评分冒烟已经完成，允许后续启动；它只重评分3个已生成窗口。
- **80731_0 + 80721_1 + 80721_2 + 80721_3**：四个独立1×A6000正式生成分片。80721_1在node15，_2/_3在node20；80731_0在接收核对时PENDING A6000。
- 80731_0依赖afterany:80721_0，确保旧worker停止；启动脚本将旧部分shard_00及可能的旧收据备份到blocks的`retired_80721_0`，再生成。不要手工删除或混用该备份。
- 80722合并依赖 **afterok:80721_1:80721_2:80721_3:80731**，不再依赖整个80721数组。
- **80723评分已改A6000**，80724汇总。CPU合并/汇总仍挂3090/4090分区但不申请GPU。
- 有意取消的80721_0不是新模型失败，不能因此重提整条链。

资源修订：`.../a6000_resource_revision/HANDOFF.json`、`SUBMITTED.json`、`STATUS_ONCE.txt`；顶部HANDOFF指向此修订。该目录历史arm名`fresh4`只是loader名，当前权重是累计8epoch，不要误标4epoch。
评测输入4Context RGB+K，输出4Novel，Target8=4Context+4Novel。正式11项在`fresh4/RESULTS.json`的target8；另有novel4、original_target6重建。完成时看FORMAL_COMPLETE/SUMMARY_COMPLETE及顶层COMPLETE，CSV为`fresh4/formal_11metrics.csv`。
blocks：`/space/blocks/mawb_instok_Dfresh8_eval4_pathfix_20261109_v1`。

### a组Token+GS质量头

目录：`experiments/instok_a8_tokenGS_quality_20261108_v1`，blocks同名加mawb前缀。
作业807xx之前这条链：80479冒烟、80480_0..3特征缓存、80481合并、80482拟合、80483_0..3导出、80484合并、**80485评分**、80486汇总。
08:14时：训练/缓存/1860窗口导出均完成；80485在node12单3090评分，Native语义已完成，Rank日志161/1860，之后Cal；尚未RESULTS，不能提前报最终指标。
FIT_COMPLETE PASSED，74753参数、6个张量更新，最低head-devMSE选第13epoch，训练总2700steps；dev MSE .0275601577。源骨干0更新。
源码commit **7f5841c208befaeae5c00a3be6af68bf3fa27445**。

历史最佳C8_Cal配方：冻结当前a8，不复用旧Baseline8特征/质量权重；Token256+GS32，train-only均值方差，std>=1e-4，标准化clip[-10,10]，LN(Token)后concat GS32、Linear288→256→GELU→Linear1→sigmoid。AdamW .001/WD.0001，batch1024，clip1，seed31415，max100/patience12，head-devMSE选模，固定Cal gamma=.25。class-agnostic Context最终二值mask的最大IoU监督，保留原NMS/no-object/.05 class阈值和empty-query策略。1072train/119head-dev场景，后者被骨干训练见过；正式312场景不参与训练、归一化或选模。
特征只用GT-free生成GS和预测Context相机；监督label跟随a原始GT渲染Context mask路径，不能把GT相机写进descriptor输入。GS32分块8query，CPU与原公式等价验证。Native/Rank/Cal来自同一forward缓存，RGB/depth共享不变；Rank只改instance score，Cal再做pixel competition。不能声称质量头提高PSNR，也不能当作文本头。完整完成后按11项看收益，PQ可能下降。

### 1024token、2view、4epoch：官方现状SH4+FoV重训

目录：`experiments/instok_1024_SH4officialFoV_2view4ep_20261108_v3_descriptorfix/official`。
源码 **f4bede233f9a692b2eb70f061eef48e6c6d770a5**。
80367冒烟通过；80368训练4172updates完成、frozen_updates0；80369导出完成；08:14时**80370评分**在node15单A6000，语义1241/1860；80371汇总待依赖。未有正式RESULTS时不得填最终数字。

用户选择严格官方现状：SH4配置每通道25系数，但当前官方CUDA只算前16个（有效SH3），不自己实现真正SH4。RGB/深度用官方FoV；特征提升与语义mask保持full-K。主模型SH1有23维GS属性，SH25版86维；真实局部descriptor已修复GS86→原DC RGB兼容，不能再使用只支持23维的旧路径。
旧80190缺CUDA12 runtime、80266真实descriptor失败且0更新；都被此v3替代，不复活旧训练。编译只适配GLM声明/链接真实CUDA12，未经数值算法改动；全局环境不覆盖。

### 六项论文受控消融

根：`experiments/instok_baseline4_six_paper_ablations_4gpu_20261108_v4_allrtx`。
共同源码 **5a82359f707b504a999d2bcf4cfa9b16eaf5738d**，各arm不同configuration。
以适配1024token/2view/4epoch Full Model为基线，均4GPU累积2/globalbatch8、4172更新。不是对a8+质量头做消融。

|实验|smoke/train/export/score/summary|08:14证据|
|---|---|---|
|no_preadaptation|80427/80428/80429/80430/80431|训练2380/4172，node18 4×4090|
|no_geometric_anchor|80432/80433/80434/80435/80436|训练2440/4172，node14 4×4090|
|no_superpoint_query|80437/80438/80439/80440/80441|训练完成，80439导出node17 4×4090|
|anchor_membership|80442/80443/80444/80445/80446|全流程正式完成，RESULTS/FORMAL/SUMMARY通过|
|no_semantic_lifting|80447/80448/80449/80450/80451|训练2050/4172，node14 4×4090|
|no_local_descriptor|80452/80453/80454/80455/80456|训练700/4172，node13 4×3090|

六项干预源码`tokengs/models/paper_baseline_ablation.py`，入口`train_paper_baseline_ablation.py`，导出`export_paper_baseline_ablation.py`。NoPre是跳过几何适配、保留官方预训练和相同架构；NoAnchor同时恢复原生绝对XYZ及learned-token初始化；NoSP保留同场景query数量/source-superpoint监督，只换初始化；AnchorMembership均值池化64child构造后特征再预测并广播；NoSemanticLifting去投影证据和gate；NoLocalDescriptor去child几何/index residual，保留其他融合。全部保留梯度隔离。**w/o Gradient Isolation没有在本轮六项中提交**，不可拿历史候选伪装严格对照。

## 3. 已完成结果（11项完整来源）

- 08:14汇总：`docs/all_jobs_status_20261109_0814.md/json`。
- 已完成10组全部11项与Novel4：`docs/all_jobs_completed_metrics_20261108_2224.csv`。
- 最新五列完整11项（SIU3R实测、Full Model基线、AnchorMembership、a配对full-K/FoV）：`docs/SIU3R_11metrics_report_20261109.csv`。
- 新完成明细：`docs/new_completed_11metrics_20261109_0814.csv`。

无重训FoV对照已全完成80212–80217，根`experiments/instok_a_SH1_officialFoV_eval_20261108_v2_pathfix`，1860窗口312场景、源参数0更新、正式结果SHA一致。配对full-K/FoV：Target6 PSNR24.759616/24.400340，delta−.359277；Novel4 24.460207/24.129230，delta−.330977。仅换渲染没有改善当前SH1模型PSNR，不外推SH4重训效果，不把光栅差异全部归因主点。当前配对full-K重算和历史a记录有少量差异，不能覆盖旧结果。

AnchorMembership正式：AbsRel .05628147、RMSE .16493858、PSNR23.89522877、SSIM .7657270、LPIPS .30493073；Context mIoU58.232723、mAP25.952637、PQ67.288692；Target mIoU58.206792、mAP24.799471、PQ65.907923。
Full基线：.05622255/.16496270/23.90092430/.76609824/.30640649；Context58.236803/26.010951/68.555440；Target58.059914/24.736927/66.682157。PQ下降而部分mIoU/mAP略升，不能说所有理解项都差。

SIU3R官方2view实测已全完成79316–79320，根`experiments/siu3r_public_epoch100_official2view_parallel_20261108_v1`。Target6 PSNR25.958373、Novel4 PSNR25.397017。LPIPS实测.190943，不是论文.1841；其他完整值见CSV。

a=1024训4epoch→4096再4epoch：源`experiments/qpanchor1_instok_tokenonly4096_continue_4gpu_a6000_20261103_v5/continue`，SHA **2a95a323503eedf2ec196273f48dd16064309dfbad8d139af04d6331d7129f23**，源码9faae42。历史Target6 PSNR24.763333、Novel4 24.462279。
b=4096从零4epoch→再4epoch：源`experiments/qpanchor1_instok_tokenonly4096_fresh4_continue4_20261105_v1/continue`，源码aa19bb2；历史Target6 24.668150、Novel4 24.371320。a对b差约.0952/.0910dB，不把该差归因质量头。

旧D两组4view评测已完成：`experiments/qpanchor1_instok_D_pair_custom4view_eval_20261106_v1`。fresh4 Novel4 PSNR25.100639；continue8为基线微调路径，Novel4 25.396840。**这不是当前D从零续训8epoch的新结果**。
SIU3R公开权重custom4view Novel4 PSNR19.444136，Target8 19.423483。2view/4view不能混排Target均值。

LSM正式Context文本mIoU **18.5473869%**，564表达141场景；`experiments/lsm_context564_officialBN_devlocked_20261106_v1/RESULTS.json`。官方BN恢复＋开发集固定background/−.02，与论文19.25%接近但不称完整复现。Novel无清单未对齐。当前没有新增训练语言头。

## 4. 口径与架构：讨论论文时必须准确

- Context RGB+已知K用于生成；GT外参/K只在生成之后渲染监督/评测。不能恢复旧GT相机生成、Target RGB标定或场景GT拟合尺度。冻结适配Omega预测Context几何，场景固定.15单位/米。
- 1024/4096是重建token/anchor数，每个64GS，对应65536/262144GS；物体query按场景动态，通常max512，D从零方案SP999，不把两者混为一谈。
- 理解query的anchor-token cross-attention现实际返回0增量；image-memory CA/self-attention仍有，几何参与状态更新，重建特征参与mask语义读出。梯度隔离保留，不能写理解反哺重建的双向有效更新。
- 2view原协议Target6=Context2+Novel4；4view custom Target8=Context4+Novel4。用户当前11项主汇报前5项来自对应Target总集合，另列Novel4。
- 自动论文表`paper_ablation_tables.py`刻意用Depth=Target6、NVS=Novel4，与旧Target6总均值汇报不同。读论文表caption/CSV时必须标注，不混填。评分深度含官方逐帧scale+shift，不单独证明绝对尺度。
- SH阶数是颜色属性维度，SH1权重不能推理直接补成训练过的SH25；FoV/full-K是渲染路径，可做固定系数推理对照。SH4训练同时改颜色容量与渲染，不能宣称隔离二者各自因果。

## 5. GitHub阅读与本轮发布

仓库公开：`https://github.com/fufuforu/ssst`。
近期分支：`paper/instok-experiments-20261109`；入口`RECENT_EXPERIMENTS_ZH.md`、`PAPER_PROMPT_ZH.md`和`paper_records/instok_20261109/SOURCE_INDEX.json`。
10个实际执行代码variant、16条训练实验索引（包括六项独立消融配置），每个有源SHA和source_overrides；新源码子集可用标准库`verify_sources.py`逐文件验证/还原。root保留已发布a9faae42共同源码，不能用根某一个类推断全部实验；先按variant找到差异文件。
旧11月4日发布commit c3c1977218c2eae1e4f413eeb91aca57b6b7cf0a保留。执行commit与GitHub发布commit不同，不能把本地执行SHA当作保证存在的GitHub网页链接。源权重/数据/编译二进制不上传，保留许可和外部依赖记录；集群路径未改成伪造的开箱运行配置。

本轮只做文档和GitHub同步，**没有为制作交接而再次轮询或改变实验**。D的A6000资源调整是前一个已授权任务，已单独记录。新对话先按用户下一步要求检查上述实际有效作业与结果收据，避免重复提交。
