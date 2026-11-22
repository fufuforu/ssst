> 2026-11-22 协议修正：主评测直接沿用历史SIU3R官方协议及B0历史Epoch4分数；文中此前float RGB/raw米制深度方案降为诊断，正式表格不与其混用。训练与模型不变。

# Phase 0 代码与Baseline审计

审计对象为本地可运行的InstTok预适配后QPanchor1正式fresh4版本，不以论文公式替代代码。旧`structure_aware_token_20261121`是载入已训练Decoder后2000步续训，且有限盒边界未激活，本实验不复用它的训练结果或方法。

## B0身份

- 正式目录：`experiments/qpanchor1_instok_numericfix_20261102_v4/adapted/`。
- Checkpoint：该目录`train/checkpoint_final_live.pt`，SHA256 `b94408a7289dbaf0c490490411c3881fbbc26dde50075b26c8368425c03036fa`。
- 历史代码：`experiments/qpanchor1_instok_numericfix_20261102_v4/code/`，commit `f82acb35f7480d82342fa8b2edc46077722419d8`。
- 模型、训练、优化配置：`adapted/configuration.json`；完成收据`train/TRAINING_COMPLETE.json`确认4Epoch、4172updates、world8/global8；耗时41330秒，8卡。逐rank训练日志`train/updates_rank00.jsonl`等。历史最终模型保留live权重，不是EMA。
- 源零步理解权重：配置中的`source_checkpoint`，SHA256 `bf5b5325adcc8346eb89ebdceac36149c510402d18e8c7dd0c8fe8046f245397`。原`initialize_adapted_zero`只复制零步理解参数，重建网络使用seed42随机构造，不加载该checkpoint的已训练重建参数。
- 原训练脚本`code/scripts/train_qp_anchor_instok_adapt.py`；原评测链`export_qp_anchor_instok_adapt.py`、`instok_adapt_pipeline.py`。本次统一评测`sprecon/evaluate.py`。
- 训练集8337窗/1191扫描，`/space/mawb/ssst/group_plus/object_locus_panoptic_full1201_8gpu/manifest.json`；正式评测1860窗/312扫描，`experiments/qpanchor1_instok_numericfix_20261102_v4/cohort.json`。视图使用原始固定选择，不另选有利子集。
- 历史Novel结果23.6706085 PSNR、0.7624269 SSIM、0.3114336 LPIPS。原历史depth使用SIU3R scale-shift评分；本次新报原始米制MAE/RMSE，因此历史深度不能直接横比。历史PNG量化与float评测也需区分。

## VGGT与监督边界

B0冻结的是从官方VGGT出发，经过3129updates/3Epoch、RGB+已知K预适配后的骨干，并非直接冻结官方原权重。完成收据`experiments/qpanchor1_instok_adapt_20261101_v1/pretrain/train/TRAINING_COMPLETE.json`，权重SHA256 `e75fb0500098892f14cbe227d4ea1214a9f24d8b44a44e585d1388495efa28c4`。本次B1/B2复用同一已完成骨干，不重新预适配，训练时保持冻结。已知Context K参与深度反投影，Context外参来自预测；GT相机仅进入渲染监督或评测。生成只接受两张Context RGB和K。

原理解分支使用语义/实例标签训练，但其RGB重建与理解梯度图已隔离。新超点聚合直接从冻结VGGT四层特征独立投影，不读取理解分支已训练内容或标签，不通过理解梯度更新重建。本次保留原理解分支以最少改变原训练流程，并在真实smoke上重新检查图隔离。

## 实际重建数据流

|位置|实际实现|
|---|---|
|几何|`instok_metric_omega.py`预测camera/depth/conf，已知K反投影，第一Context统一坐标，public单位为.15单位/米；`instok_numeric_stability.py`剔除预测深度在固定物理frustum外的点|
|候选|`dual_stream_initialization.seed_anchors`逐视角保留置信度top80%，48×48每格最可信点；非全局top-k|
|Anchor|确定性全局FPS1024，起点为距候选均值最远点；第6近邻半径裁剪至[.01ell,.3ell]，ell为场景RMS尺度|
|初始内容|`native_scannet/anchor_geometry.py`：learned gs token + 归一中心/半径/RGB两层MLP + 源像素四层VGGT融合特征LN/Linear；前置eye token|
|几何Decoder|12层，2048宽；`dynamic=False`，中心半径在Decoder层间不更新|
|Child|parent Linear到64×10，前三维raw XYZ；不是64个独立可学习child query|
|实际位置|`pos=mu[:,:,None,:]+radius[:,:,None,None]*raw[...,:3].float()`，没有tanh、radius随child学习或position clipping。native中心/半径是public×4；输出GS转public乘.25|
|其他GS参数|scale/quaternion沿用native激活。注意native partial的scale/rotation布局与最终23维GS布局不同，B2直接保留激活输出的后三维以后所有字段|
|外观|6层post-RGB decoder，更新后几何token连接SH1/opacity，RGB/Plücker memory，post_detach_query=False|
|Renderer|原SH1 full-pixel-K gsplat，二进制hash `82403af8b36fb4b64774afc7462ea6611896fcfe7a02785098bce9ff50d8d751`；黑背景，物理.1–100m|

实际损失是L1+.2SSIM+visibility，早期预测点云Chamfer/opacity退火，LPIPS在总步数1/3至1/2从0到.05；不能写成仅RGB或新增GT几何监督。具体权重由原`native_scannet/core.schedule`保留。

## 理解分支真实Superpoint实现

复用封存源码`tokengs/models/unified_superpoints.py`，关键函数是`esam_image_partition`、`lift_context_cloud`、`labelled_voxel_partition`、`PointNeighborhoodEncoder`及`SuperpointQueryInitializer`。

1. SAM masks按面积降序写入，小mask覆盖大mask，未覆盖区域采用固定random_state42的XYZRGB KMeans（8簇）。按视角赋独立ID，不猜测跨视角实例。
2. 预测pointmap已经在第一Context坐标系内；48×48最高置信候选并补每个SAM区一个有效点，避免小区在格采样中消失。与原全局FPS的20%阈值策略不同，属于H1初始化变化，B1/B2一致。
3. 同标签体素采样，场景尺度相对voxel .01，最多4096融合点；通过增大voxel达到上限，而非任意删区。不同视角ID不同，因此不会跨视角合并superpoints。重复同表面观测仍可能分属不同区。
4. point-to-superpoint、source-to-point、source_indices均已有精确映射。Anchor归属来自区内FPS，支持点归属也直接由映射约束，不做最近超点中心猜测。
5. 两层局部邻域MLP编码（k12），局部offset形状MLP、按区max shape、sigmoid几何权重、加权mean点特征，再加归一center/radius位置MLP和LayerNorm；输出256维。不是只抽超点中心特征。
6. 既定配置max_superpoints=512，超过时显式报错，不截断。实际有效超点数量、点数分位数和失败率必须由GPU真实数据统计，本文件不填假数。完成后见SUPERPOINT_DISTRIBUTION.json和SUPERPOINT_USAGE.json。M>1024不会由当前上游正常输出，分配器仍独立测试该边界，并记录空间FPS选择的未覆盖ID/点数，不跨深度层合并。
7. SAM区不保证几何纯净，可能跨前后景；未覆盖KMeans和预测pointmap亦有误差。不能宣称超点等同GT实例或连续表面。
8. 可在冻结VGGT上执行；只有新投影、邻域编码/池化训练。SAM走原只读cache，失效时运行相同冻结SAM，不写历史cache。正式timing分开记录SAM、冻结几何、token初始化及中心生成；端到端包含这些费用，不用缓存Decoder耗时冒充完整推理。

## 验证状态

CPU单测日志见LOGS/CPU_TESTS.log；真实B0 strict CPU加载见CPU_CHECKPOINT.json。GPU前反向、真实65,536 GS渲染、梯度隔离与支持扰动检查由smoke执行，提交状态不能替代通过收据。本任务遵循`/space/mawb/AGENTS.md`：完成准备后提交一次链式作业，只做一次有界状态核对，然后停止轮询。

已完成独立split核验：8337训练窗/1191扫描/561物理房间，1860评测窗/312扫描/142物理房间；物理房间交集为空。房间按sceneXXXX前缀合并不同扫描。完整收据见DATA_SPLIT_AUDIT.json，配对bootstrap以142个房间为单位，不把312次扫描当作312个独立房间。
