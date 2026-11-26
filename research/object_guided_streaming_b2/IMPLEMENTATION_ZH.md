# Object-guided Streaming TokenScene3D B2 实现与交接

更新日期：2026-11-26。

## 0. 当前状态与阻塞

这是独立 B2 实现草案，尚未完成正式 GPU 验证，不能称为训练完成或已验证收敛。

- 原 A2 和 Streaming V1 的代码、权重、训练结果均保留。
- 新代码在本地 `outputs/object_guided_streaming_b2_20261126`，目标服务器目录 `/space/mawb/object_guided_streaming_b2_20261126`。
- 服务器 `3dimage-cl-new`（192.168.1.240）的 `/space/mawb` 路径显示容量约1.5T、占用100%、可用0；底层 `/space` 显示总193T、剩余39T。疑似用户/目录容量限制，具体配额机制尚未确认。首次上传失败，服务器 B2 目录含不完整/空文件，不可直接运行。
- 使用内存 ZIP 导入方式在服务器执行 CPU 测试，避免服务器写盘。最新已完成20项测试，均通过；日志与范围见 `CPU_TESTS.log`、`CPU_TESTS.json`。
- 生产A2构造器CPU审计通过：trainable 1,117,493,016、frozen 1,237,554,777，12层重建/6层颜色模块；严格预适配身份校验通过。单帧4096锚点已在合成CPU输入验证唯一性，真实图像条件、完整decoder前向/反向、CUDA渲染、最大16384 Token、四卡AdamW仍未实际运行验证。
- 尚无 GPU 作业号、显存/速度实测、短程训练结果、正式训练 checkpoint 或新的可访问 TensorBoard 服务。
- Admission 阈值目前为待标定初值，不得直接宣称已经由真实样本标定。
- 空间恢复后应先部署并执行下述 GPU 门槛，通过后才允许正式四轮训练。

## 1. 已阅读和复用的代码

A2 源目录：`/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2`。

重点检查了原生 `native_scannet/anchor_geometry.py`、`native_scannet/core.py`、`sprecon/model.py`、`sprecon/allocation.py`、`sprecon/budget_variant.py`、`qp_anchor_joint4.py`、`qp_anchor_unposed_gt.py`、`qp_anchor_instok_adapt.py`、`instok_metric_omega.py`、`unified_superpoints.py`、GFM查询、SH1渲染器、renderer transpose、A2分割与panoptic评测入口。V1的model/state/encoder/decoder/objects/data/loss/train/checkpoint/日志实现已核查。

V1工具代码复制到本版本自己的 `streaming_v1/` 中，未原地修改旧实验。B2入口全部在 `b2/`，旧V1 train/factory不作为B2生产入口。复制工具包中的encoder新增confidence/taps输出，renderer增加特征单独渲染及FP32伴随隔离。

## 2. 实际 Pipeline

### 2.1 当前帧编码与坐标

仅当前256 RGB及4维K进入 `Model.step`。冻结的已适配Omega在512分辨率提取四层2048维特征、预测深度与confidence；冻结SAM提供当前mask；新训练的语义模块处理Omega多层特征。原适配权重由 `FrozenMetricOmega` 严格检查官方SHA、适配代码SHA、3129步完成收据和权重SHA。

当前图像特征映射至256维，加入图像位置与K信息。复用四个双向流式交互块更新历史空间latent及当前图像特征。相机头预测6D旋转和三维平移，第一帧固定单位位姿；深度残差头对冻结先验做乘性修正。反投影与所有历史token处于第一帧场景坐标系。

### 2.2 单帧4096个候选token

复用A2 `SpatialInitializer`、Superpoint pool、capped sqrt-count分配及物体内部FPS。由于A2原48×48单视角采样不足4096，本版本单帧采样grid96，max_points12288，point_voxel .002。若融合后不足4096，改用当前帧密集有效点中的去重支持点，仍按SAM分区执行原分配，而不是重复锚点。若独立有效几何最终不足4096，明确报错。

原A2精确来源像素的四层GFM查询、anchor_visual与Superpoint结构投影保留；结果映射为256维持久latent，并查询已经吸收历史信息的当前帧特征。该映射是流式适配，不应宣称整个B2与原离线A2计算完全等价。frame-local slot编号0..4095只用于A2 slot embedding；持久parent token ID独立分配，接纳后保持不变。

### 2.3 历史与候选分别解码

更新后的历史latent先解码得到当前历史Gaussian场景；当前4096候选独立解码65536 GS。两者共享完整12层A2重建decoder和6层颜色模块、同一16子GS参数头。没有历史GS主状态缓存。

decoder接受任意场景token长度，slot embedding按每个token保存的frame-local slot检索，不能直接拿全局parent ID索引4096长embedding表。最终场景没有4096上限，不截断历史token。每token完整16 GS。

### 2.4 分别理解、匹配、融合

当前候选场景通过renderer transpose获取语义证据并更新候选语义状态。SAM mask经面积检查和mask NMS后初始化当前对象query；query只跨注意力读取空间和图像证据，不增加全局Object Query Self-Attention。

历史对象query与历史语义记忆对更新后的历史GS重新计算逐GS membership。候选query同样独立生成候选GS membership、类别及语义/实例/全景输出，接受Solo理解监督。

候选对象几何范围由关联GS与当前渲染贡献估计。匹配使用identity cosine、归一化三维距离、类别分布相似度、历史置信度，经已有affinity MLP评分；Hungarian在所有active历史槽位及独立birth选项之间做一对一选择。空间距离门槛仅限制前向选择，训练CE仍使用学习到的logits。候选置信度、birth概率和空间范围均有配置门槛。

matched对象通过可训练GRU融合，不更换ID。可靠birth占用空闲槽位；槽位耗尽只记录overflow，不覆盖既有ID。不可见且未匹配对象query保持不变。融合在Admission之前执行，因此后续即使零token接纳，对象仍可以更新。

### 2.5 Object-guided Admission

仅对已预测的新旧场景执行规则判断，GT不进入接纳。对高置信匹配实例，在对应历史实例内建KD-tree检索；stuff/不确定归属及可靠新对象回退到全局历史几何。新物体提高接纳优先级，但也检查全局历史覆盖。

第一次无历史场景，4096 token全部接纳。后续根据逐GS新颖性汇总到其16子GS对应的parent token，选择整个token。

### 2.6 最终状态

拼接更新后的历史token及被接纳候选token，重新解码统一场景。仅此时把当前二维证据写入持久语义记忆一次，并用融合后的全部持久对象query重新计算完整场景membership。候选分支语义更新是独立临时状态，不重复写历史状态。

持久状态包含空间latent/中心/半径/来源slot/创建步、外观、语义token/置信度、对象query/ID/identity/中心范围、相机、parent ID、最终软association。没有RGB、历史图像KV、显式GS参数、淘汰模块或测试时优化。

## 3. 初始化和冻结

`b2/factory.py`直接构造A2网络，不调用旧 `load_a2`，不加载 `checkpoint_final_live.pt` 或完整A2任务权重。仅沿用官方Omega、已验证的Omega预适配及SAM预训练资产。

12层decoder、6层颜色模块、slot embeddings、anchor模块、语义与理解模块均为fresh初始化并训练。Omega和SAM冻结；已有Omega intrinsic conditioner随已适配主干冻结。新增流式、相机、深度修正、Matching、Fusion与membership均可训练。

启动时保存每个参数的名称、形状、来源与冻结标记，打印并保存可训练/冻结数量。生产构造器CPU实测为1,117,493,016可训练参数和1,237,554,777冻结参数，记录见 `FACTORY_CPU_AUDIT.log`；这不包含GPU反传/优化器显存验证。

## 4. 匹配监督

候选分支和完整场景用渲染实例mask、类别代价、BCE/Dice做Hungarian GT匹配，得到query→场景一致GT Instance ID。监督端另行维护以前观测到的GT ID集合，以及预测active持久槽位的GT对应关系；不可见对象对应关系不因当前帧无标签而清空。

已有且存在历史槽位的GT对象监督到相应历史query；此前未出现的有效GT对象监督到New类别。此前已出现但没有历史有效槽位的对象记录missing_history，不作为真正birth正例。无效query只可作为birth负例。损失为matching CE及birth BCE，辅以已有identity对比损失。birth BCE避免第一帧只有一个New分类时CE恒为零而无法校准birth。

GT对应表仅存在于loss/evaluation函数中，模型step签名不接收GT。前向Hungarian、Birth、Fusion、Admission完全使用预测量。

## 5. 冗余公式和参数

候选GS `g` 的最近邻集合由CPU `scipy.spatial.cKDTree` 查询获得，不创建Gaussian全量两两距离矩阵。默认每个候选查询8个欧氏近邻，在候选分块8192内计算支持距离。检索属于几何近似，欧氏KNN后再评估各向异性距离，并非全局Mahalanobis精确最近邻。

历史协方差 `Σh = Rh diag(sh²) Rhᵀ`，候选支持用 `diag(sg²)`；两个尺度均裁剪到 `[0.00015,0.015]` 公共坐标单位，防止巨大历史GS覆盖所有区域。

`d(g,h) = sqrt((μg−μh)ᵀ (Σh + diag(sg²))⁻¹ (μg−μh))`。

`novelty(g) = clamp((min_h d(g,h) − 1.0) / (2.0 − 1.0), 0, 1)`；距离≤1定义为充分覆盖、新颖性0，距离≥2为新颖性1，无有效历史邻居为1。内外门槛均在配置中。历史opacity最低.01。候选opacity最低.01，当前视角伴随渲染mass最低1e-5；无贡献GS不增加token新颖性。KD-tree及规则判断在no_grad/FP32中执行，离散选择不传梯度。

高置信实例条件：最大membership至少.55，第一/第二membership差至少.1。可靠Existing限制在同一persistent槽位内；不因其他实例靠近就拒绝。新对象和不确定归属必须检查全局几何。

这些只是初值，尚未真实数据标定。GPU preflight会保存中心距离、尺度、opacity、渲染mass与association的0/10/50/90/99/100百分位；需要据此决定初始阈值，重新固化配置与源SHA。

## 6. GS到Token聚合

逐GS权重为实际当前视角伴随mass，乘opacity/数值/贡献有效性掩码。每16个子GS：

`token_score = Σ(weight × novelty) / Σweight`。

默认接纳门槛.25；新对象权重比例将其下调，最多乘.6。前100个optimizer update采用门槛乘.5的保守筛选，不另训B0模型。若某个子GS新颖性≥.8且占本token贡献≥.05，保护该token。全部有效子GS已覆盖则拒绝；无有效贡献则拒绝。接纳token仍保留全部16 GS，允许其子GS分属不同物体。

## 7. 数据和前缀监督

复用V1已冻结manifest的场景pack与窗口，不重复构造新的数据划分。原4Context+4Target中的最后一个Target位于C4之后，不使用；前三个严格满足C1<T1<C2<T2<C3<T3<C4。源窗口为3162 train/1652 val，而非A2的8337/1860。

每个Target用GT深度与相机反投影检查其在对应前缀Context联合视野中的覆盖，8像素步长采样、深度一致性容差.1m，覆盖≥.3才启用该Target的监督。该GT检查仅作用于监督范围，不进入encoder或前向状态。实际覆盖统计由GPU preflight样本metadata和后续训练记录输出；全量统计尚未生成。

Step1仅C1；Step2为C1/C2及有效T1；Step3为C1/C2/C3及有效T1/T2；Step4为全部Context及有效T1/T2/T3。没有未来Context监督，没有用0伪造不存在的history/novel指标。四步完整BPTT。单rank单scene微batch，无空间token padding；跨rank可有不同长度。

底层RGB256、K、c2w、米制depth、打包semantic/instance读取复用已验证代码，公共单位固定.15/m。

## 8. 损失和训练配方

完整场景每步按监督视角平均，四步再平均。RGB沿用L1+.2 A2原SSIM+LPIPS。LPIPS参考A2，在正式总预算前1/3为0、1/3至1/2线性增加至.05。保留V1已存在的depth L1权重.1、pose rotation/translation权重.1，不另加新几何loss。

理解原子损失沿用类别CE、mask BCE+Dice、stuff BCE+Dice、语义NLL：`2*class + 5*mask + 2*stuff + semantic`，总理解权重.1。新增matching CE+birth BCE权重.1，identity contrastive权重.05。Solo reconstruction权重1、Solo understanding权重.1；第一帧复用RGB结果且只计一次，candidate/full理解在该帧平均，不双倍计权。零权重LPIPS只记录无梯度诊断，非零权重使用activation checkpoint；逐GS child membership按256 token分块checkpoint，减少多分支完整BPTT中间激活。

AdamW：lr1e-4，betas(.9,.95)，eps1e-8；矩阵WD .05，bias/norm不衰减；5% warmup+cosine到.1倍最低LR，clip norm1。原A2理解分支独立warmup/隔离优化没有原样照搬；本版本是联合流式匹配/融合训练，必须记录这项差异。

计划四卡×每卡microbatch1×累积2，globalbatch8，四轮。若沿用3162窗口，补齐为396更新/轮，总1584更新；这不是A2的4172更新。短程测试复用正式时间尺度，不人为把LR和LPIPS调度压缩到128步。

动态图使用按参数固定顺序的bucket梯度平均，然后ZeRO AdamW分摊优化器状态；全局未使用参数保持grad=None，本rank未使用而其他rank使用的参数贡献零梯度。该分布式实现尚未实测，四卡短程测试是强制门槛。

## 9. TensorBoard与验证

训练指标按microbatch、rank聚合；只有rank0写同一global optimizer step。不存在的视角tag不写。

- `train/stepN/recon/{solo,current,history,novel}_{psnr,ssim,lpips,depth_absrel,depth_rmse}`。
- `train/recon/...` 为各有效前缀的摘要。
- `loss/{total,scene_reconstruction,solo_reconstruction,scene_understanding,solo_understanding,object_matching,pose,depth,identity}`。
- `object/stepN/...` 和 `object/...`，matching/birth比率先聚合TP/预测数/GT数再计算。
- `admission/stepN/...` 记录接纳数、总长度、分类别接纳率、GS/token新颖性、冗余比例。
- 固定间隔记录历史更新后、接纳前PSNR与完整场景PSNR差。
- `optim/...`、`system/...` 保存LR、gradnorm、显存与耗时。

每100步固定均匀抽取16个验证窗口，写 `val_subset`；每epoch完整验证，写 `val`。mIoU累计confusion，mAP复用A2候选阈值与TorchMetrics COCO segmentation AP，在验证scope跨窗口聚合；PQ复用A2 assemble_panoptic输出及IoU>.5判定，但累积类别TP/FP/FN/IoU后求均值，不把mini-batch均值冒充完整验证。这个聚合方式与部分历史A2局部report平均window PQ不同，需要在对比时标注。

可视化包含GT、Solo、历史场景、完整场景、Novel RGB、GT/预测深度、语义/实例/全景与候选token接纳。实例颜色由persistent ID确定。较昂贵的距离/association直方图只在固定验证样本记录。

完整验证目前由rank0执行，其他rank同步等待；已设置24小时collective timeout。这是保守实现，会占用空闲的其他GPU，验证耗时需要实测后再优化，不能隐瞒开销。

计划目录：`/space/mawb/object_guided_streaming_b2_20261126/tensorboard/{short,formal}`。

服务脚本：`python tensorboard_service.py`，自动选择6008起的空端口并保存实际地址；不会更改旧6006/6007服务。尚未启动。

手动启动示例（恢复磁盘后）：

```bash
PYTHONPATH=/space/mawb/.tb_deps python -m tensorboard.main \
  --logdir /space/mawb/object_guided_streaming_b2_20261126/tensorboard \
  --host 0.0.0.0 --port 6008 --load_fast=false
```

远程访问：`ssh -N -L 6008:127.0.0.1:6008 mawb@192.168.1.240`，浏览器 `http://localhost:6008`。如端口已被占用，以服务收据为准。当前没有B2 event，不能期待已有dashboard。

## 10. GPU门槛和训练提交

目前CPU20项PASS（含两进程Gloo同步测试）。包括第一帧4096预算的Admission输入测试、同实例检索、new-object几何回退、巨大尺度保护、无贡献拒绝、混合parent保护、因果性、早期latent梯度、全拒绝候选Solo梯度、父子索引、不可见状态、满槽、matching/fusion梯度、missing-history标签、空候选完整损失和前缀/几何覆盖检查。完整decoder/真实图像4096初始化尚未验证；实际A2分配器合成单帧CPU测试得到4096唯一像素与中心、重复比例0，且初始化投影有梯度。

空间恢复后：

1. 重新上传并校验所有文件；服务器当前B2副本不可用。
2. 复制V1只读manifest，复用原hash-keyed解压cache，避免再复制一份数据。执行 `prepare_jobs.py`，生成config、sbatch及SOURCE_SHA256SUMS。
3. GPU运行 `python -m b2.preflight --root ...`：真实4帧4096×16、完整decoder、渲染、loss、反传、GS/token索引、早期状态和拒绝候选梯度、距离/尺度/贡献统计。
4. 单独执行 `--worst-case`，仅用于压力测试，强制保留候选以测试16384token/262144GS完整BPTT；不训练B0对照模型。OOM先检查重复graph、activation/attention/AMP，不能缩减核心设置。脚本当前规划A6000 48GiB，尚未实测是否足够。
5. 通过后四卡运行128个optimizer update短程训练（至少100），检查所有指定梯度、PSNR趋势、理解loss、接纳退化、TensorBoard及optimizer内存。
6. 只有三个 `COMPLETE.json` 均PASSED，且short≥100实际四卡更新，`submit_formal.py`才允许提交四轮。新正式训练从fresh模型开始，短程验证权重不混入正式训练。

提交后遵循 `/space/mawb/AGENTS.md` 的一次有界检查后停止轮询；用户当前任务未授权后台长期轮询。

## 11. Checkpoint

只保存明确枚举的全部训练参数与非冻结buffer、完整AdamW状态、各rank RNG、采样进度、config及冻结Omega身份，避免重复保存巨大固定资产。恢复时精确检查key集合与shape、配置和资产身份，在CPU mmap加载，复制完成后释放对象，不保留第二份GPU模型。滚动保存采用partial→原子replace，每25更新/epoch末保存。epoch末验证结果单独归档。

恢复和最大optimizer内存尚未GPU验证，不能仅因V1曾恢复成功就视为本版通过。

## 12. 文件清单与待办

`b2/`：config、state、candidates、decoder、objects、admission、model、factory、rendering、data、losses、metrics、training、checkpoint、train、evaluate、infer、preflight。

`tests/`：test_admission、test_objects、test_model、test_supervision。

工具：prepare_jobs.py、submit_formal.py、tensorboard_service.py、run_cpu_checks.ps1、config.json。

待办必须保留：释放空间并重传；生产构造器严格来源和数量检查；4096唯一候选真实测试；候选贡献阈值真实标定；最大长度CUDA/完整BPTT/四卡AdamW；恢复验证；TensorBoard event与正式指标聚合运行验证；小规模收敛；正式四轮提交与结果。

未完成上述门槛前不宣称B2已经训练、性能收益成立或已收敛。
