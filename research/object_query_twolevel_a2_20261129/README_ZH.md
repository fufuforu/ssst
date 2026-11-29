# 联合 Preflight 独立重试：只执行两次更新

88406已完成全部B2/V3/V4×seed42/43×128步理解筛选，全部权重及修正后的评测保留。筛选候选为B2，置信标志为false，尚不能认定长期优于V3/V4。

本目录仅修复screen/joint.py启动顺序：在导入screen.model及理解模块之前先load_a2/bootstrap，复用既有运行时初始化处理fused_ssim导入依赖。没有改动重建损失、SSIM公式、模型结构、权重、数据或梯度隔离。新增启动入口回归检查通过。

run.sbatch直接启动torchrun八卡screen.joint，只跑原定两步联合Preflight，不重新生成缓存、不重训理解分支、不提交正式长训。runs为只读来源的目录链接，原有训练产物不被写入；TensorBoard联合日志写入本目录tensorboard。

以下为此前流水线说明：

# 88404 部分成功后的恢复（retry2）

88404完成88个冻结A2缓存及B2/V3 seed43各128步。此目录只补四个未训练实验臂，已完成两臂只重新评测0/64/128 checkpoints。缓存PT和权重通过只读硬链接复用，不重复训练，不改预算。

修正PQ Stuff标注：墙/地面忽略GT Instance ID；未定义的空标注指标写null，不伪造零。所有实验臂统一使用修正后的评测，已完成权重不变。

旧等价检查对两次独立GPU前后向做严格比较，混入渲染/上游执行差异。旧失败证据保留，不宣称已通过旧容差。新检查在同一次实际渲染中验证额外全景装配不会修改region_mass、semantic_scores、alpha和p_class，且连续张量对象、值、grad_fn和版本不变；另做一次真实模型反向和四帧BPTT检查。没有放宽容差，正式训练路径的assemble_loss_views=False保持不变。新诊断只在GPU验证阶段打开。

TensorBoard重放已完成两臂的真实训练记录，并明确标注来自88404；所有验证曲线由修正后的指标重新计算。原失败目录和旧指标完整保留。

以下为既有结构说明：

# 88403 启动故障修复重试

仅修改 screen/cache.py 的依赖导入顺序：load_a2 完成 bootstrap 后再导入 native_scannet 和 lpips。原作业18秒内退出，无缓存/训练更新可恢复，模型、数据、种子和预算不变。原失败目录完整保留。

# A2 原生重建与两级持久场景表征

基础：88398 对应 GitHub commit `125128889ee4c61d4d2d45c32e5e61f64d3c613b`。
原目录 `/space/mawb/object_query_a2_screen_20261129` 独立保留；其158份已发布源码/配置经 SHA256 比对未变。此前待排队的88398已取消、没有训练更新。严格单帧+ScenePose目录 `/space/mawb/object_query_a2_singleframe_20261129` 保留并搁置，未提交训练。

## 实际结构

因果双帧 RGB+已知 K → 已适配、冻结的 VGGT → 预测深度/位姿与视觉特征。第一帧重复自身，不新增相机头，不研究场景定位。

A2 原生 Superpoint-aware 初始化、2048维 Geometry Query、12层 Geometry Decoder、6层 RGB+Plücker Color Decoder和训练权重保留。每帧1024新 Spatial Query与历史 Spatial Token共同解码，重新生成全场景GS。关闭Spatial Admission，四帧1024/2048/3072/4096 Tokens，对应16384/32768/49152/65536 GS。首帧原生解码器数值一致性门禁只证明同输入下解码一致，不声称完整离线A2全序列等价。

持久场景状态只有 Spatial Token 与 Object Query及其几何/身份字段。因果双帧前端单独保存上一帧RGB/K/预测相机；这不是第三种学习表征。删除SemanticState、Semantic GRU和历史逐GS语义缓存。A2中命名为SemanticMemory的模块保留为无时间状态的二维特征提取器。

- **B2**：原生SuperpointQueryInitializer生成当前对象候选，按support点数取最多100个；当前候选仅对当前二维语义特征做Cross-Attention。Affinity/Hungarian/Object GRU/Birth维护100个场景对象槽位。
- **V3**：与B2完全相同的候选初始化器和逐GS特征构造。新旧对象拼接进入统一Object Decoder；Self-Attention交互，Cross-Attention只读当前二维语义特征。保留可见性门控、Birth及TALA；无推理Hungarian、Affinity或对象GRU。
- **V4**：100个Learned Queries持续传播，Cross-Attention仅查询历史/当前Spatial Token的投影与三维位置编码。Token对象Softmax概率重复给16个children。理解路径不读取二维语义、SAM提案或超点候选，不进行语义lifting；几何可见贡献质量仍可由单通道rasterizer transpose测量。重建分支自身的SAM/超点保留。

B2/V3依据A2源码恢复 `feature = gate * current_evidence + (1-gate) * child + .1 * W_res(child).tanh()`，gate=mass/(mass+1)。child基于原生重建Token投影、几何位置编码、Child GS Descriptor及child index。不可见GS的mass=0，完全回退局部特征（含原生残差项），不积累历史语义。使用实际最终GS的父组中心/尺度计算局部描述，读取最终2048维Spatial Token；不新增中间层语义持久状态。

A2的OldA4GeometricObjectLayer虽然几何bias可更新对象几何，但其anchor读取返回零特征，不以重建Token作为对象Cross-Attention的K/V。本版B2保留原B2单帧refiner，V3保留原V3联合decoder；二者的初始化/GS关联统一，更新机制不同。并非声称复制A2全部四层对象refinement。

理解分支沿用88398从头初始化的短筛选协议，只复用A2原生超点/局部特征模块结构及初始化公式，不额外加载已训练的理解权重，避免B2/V3获得V4没有的分支预训练。共同分类/mask/identity/stuff头在同seed下初始化一致；B2/V3额外校验候选及局部特征权重完全相同。VGGT及二维语义特征提取按原88398协议加载已训练A2并冻结。理解损失到GS/重建Token的detach边界保留；联合阶段只有重建损失更新重建分支。GT Instance ID仅用于原有损失和TALA账本，不参与实际传播/Birth。

## 缓存及公平性

88398的冻结缓存原先简单累积各帧独立GS，和联合路径的“更新历史Token并重新解码”不一致。本版缓存改用同一LiveReconstruction，逐帧缓存完整重解码前缀、当前GFM超点cloud及当前帧逐GS lifting证据。后者仅是短实验固定输入，不是在线模型的历史缓存。在线每步重新计算当前证据并丢弃。

对齐当前cloud.features的来源：按实际A2 `unified_query_v1.encode_context` 使用冻结且已训练的 `gfm_projection`，替代88398 provider中的二维语义特征。原生SpatialInitializer内部本来就重新采样raw GFM并覆盖cloud.features，因此这项对齐不改变其内部重建特征路径，而是确保恢复的Object初始化器读取正确的A2同源特征。分区、预测几何及预算不变；原88398保留追溯。另修复88398 SceneDecoder中anchor归一化误把XYZ平方和写成均值的问题，与实际A2的欧氏平方和公式对齐；增加独立数值回归检查，GPU仍将与原生forward_decoder逐值对照。

V4加载共享缓存时删除二维语义、逐GS语义证据和对象提案字段；在线前端跳过二维语义提取。三版的Spatial/GS几何、相机、训练及验证数据完全相同。B2/V3逐GS局部特征每帧仅计算一次，Solo/History/Full复用同一计算图切片；超点Object初始化器做非重入checkpoint以控制逐点邻域中间激活，保持原损失权重、完整BPTT与梯度。Spatial Token ID按创建帧递增，避免状态中出现跨帧重复ID。

## 实验

沿用cohort.json中64训练场景、24验证场景、seed42/43、每臂128 updates、global batch1、完整四帧BPTT；8卡先提取共享冻结重建，再6个单卡理解臂并行。评价/筛选规则不变：novel PQ优先，AP50及current PQ破同分，两seed和scene bootstrap检查不确定性；不足则只给provisional候选。随后只执行候选的8卡两步联合GPU Preflight，不自动提交长训。

AdamW foreach=False；联合优化器状态分片。冻结重建Context/Current/History/Novel PSNR、SSIM、LPIPS来自实际渲染，TensorBoard标为frozen_reconstruction；联合阶段标为train/recon。理解验证记录mIoU/AP25/AP50/PQ及ID保持/发现/重复Birth等。没有计算的指标不填零；无实际身份检查时身份指标为null。

入口 `run.sbatch` → `screen.launch`。CPU验证收据在reports；GPU阶段以各阶段COMPLETE/FAILED收据为准，作业RUNNING不表示GPU验证已经通过。
