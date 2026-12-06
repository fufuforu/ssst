# v2训练配方逐项核对（正式训练启动前）

本版取代未训练的v1配方。CPU验证见RECIPE_CPU_VALIDATION.json；真实GPU结论只能读取本版`preflight/RECIPE_GPU_GATE.json`与`preflight/RECIPE_GPU_REPORT_ZH.md`，目前不以CPU替代GPU结论。旧目录和旧权重不修改。

## 原A2：查的是实际训练调用链

原根目录：`/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2`。

调用链为`train.sh → sprecon.train → AnchorQPInstTokAdapted → AnchorQPUnposedGT → AnchorQPJoint4 / AnchorBaselineCore`，之后`sprecon.budget_variant.install → sprecon.model.install`只改重建超点初始化/预算，不把理解初始化换成100槽GFMSAMQueryInitializer。读取了`B1/train/STARTED_rank00.json`的实际config，保存其SHA与config于reference/A2/TRAINING_CONFIG.json。不能因为同一依赖目录中存在旧100槽初始化文件，就把它视作A2实际运行路径。

|项目|原A2实际源码|v2处理|
|---|---|---|
|SAM区域|`unified_superpoints.py:esam_image_partition/lift_context_cloud`：面积降序，小mask覆盖大mask；保留每个有效区域至少一个源像素|直接复用该文件，逐字相同；CPU逐字段比对lift和pool|
|未覆盖区域|`lift_context_cloud`：XYZ + RGB×255并round，KMeans=8、n_init=10、seed42；少于8源点用一个组|保留这些组，和SAM区域一起进入理解Query；不再过滤|
|点融合/超点|按区域标签+voxel融合，保留source_to_point/source_superpoint_ids；PointNeighborhoodEncoder与形状池化|原文件复用，实际config同A2：dim256、point_grid48、max_points4096、max_superpoints512等；超预算失败不截断|
|Query个数|`qp_anchor_joint4.py:AnchorBaselineCore.forward`：每个超点一个Thing Query，再追加两个Stuff|动态Q=全部A2超点+2；删除固定100槽Learned Fallback；逐帧attention后才无效padding|
|Stuff初始化|同函数：`stuff_ln(mean(fm)+stuff_seed)`，两个种子std0.02|复用这个公式，当前帧语义memory均值+两个种子+LayerNorm；CPU直接执行原A2赋值语句比较；删除单独learned Stuff位置表|
|监督与membership|`unified_query_loss.py`源支持many-to-one；独立sigmoid|保留既有many-to-one、sigmoid、A2去重及ExplicitID|

必要适配：A2原理解特征/Query为256维、两Context联合处理；当前模型已有2048维对象解码器，保持其宽度与原有投影、逐帧因果处理不变，Stuff公式在现有2048维语义memory上应用，超点池化仍256维。不是把原A2整个模型或它的4096重建Token预算搬来；本版保持1024 Token×16 GS/帧、既有冻结StreamVGGT教师和可训练学生几何头。CPU源码一致是指原lift/pool及初始化策略，不声称两套模型数值完全相同。

## AnySplat：固定官方commit核对

官方commit `5f5e208a7dd57d52e43ea0d553a95eab526e8775`。

- [Loss源码](https://github.com/Sage-PhysicalAI/AnySplat/blob/5f5e208a7dd57d52e43ea0d553a95eab526e8775/src/loss/loss_depth_consis.py)：LossDepthConsis.forward约L132起，从depth_dict['depth']取学生预测深度；默认detach=False；MSE，没有alpha筛选，没有平均深度归一化。
- [实验配置](https://github.com/Sage-PhysicalAI/AnySplat/blob/5f5e208a7dd57d52e43ea0d553a95eab526e8775/config/experiment/multi-dataset.yaml)：depth_consis.weight=0.1、loss_type=MSE。`config/loss/depth_consis.yaml`基础权重是1.0，被实验配置覆盖，不能只看基础配置。
- [model_wrapper.py](https://github.com/Sage-PhysicalAI/AnySplat/blob/5f5e208a7dd57d52e43ea0d553a95eab526e8775/src/model/model_wrapper.py)：training_step将distill_infos交给depth_dict，再在禁用autocast时调用loss。
- [encoder/anysplat.py L384–388](https://github.com/Sage-PhysicalAI/AnySplat/blob/5f5e208a7dd57d52e43ea0d553a95eab526e8775/src/model/encoder/anysplat.py#L384)：置信度mask来自教师depth confidence，阈值为quantile(.3)，`>`该值，实际大致保留最高70%。本版按用户明确要求取最高30%，不是把该官方阈值误读成最高30%。

|设置|本版默认|与官方的关系/必要差异|
|---|---|---|
|数值损失|FP32 MSE，weight=0.1|一致；CPU用原官方forward比较数值及两端梯度|
|参考深度|当前学生预测Context深度，detach=False|一致原则；教师仅提供置信度mask，不用GT深度；学生参考端也有梯度|
|置信度|有效参考深度中每视图最高30%，ceil计数，置信度相同稳定排序|用户指定覆盖率；区别于官方大致70%及quantile边界处理|
|alpha筛选|关闭|与官方Loss一致；语义alpha阈值0.05仍按原规则使用，两者无关|
|平均深度归一化|关闭|与官方一致；不引入额外尺度拟合|
|数据集valid_mask|不覆盖教师置信度mask|官方在context.valid_mask非空时会替换confidence mask；本项目没有该额外输入mask，按有限正参考深度与教师confidence取样，不用GT深度构造mask|
|输入分辨率|518预测深度/教师confidence双线性缩放至256|适配现有backbone与renderer尺寸|
|渲染深度|现有gsplat RGB+ED期望相机z|保持本项目renderer，不迁移AnySplat的整套renderer|
|有效性|参考有限正深度、置信度有限；渲染有限；空mask/非有限loss失败|比官方nan_to_num(NaN→0)更严格，防止悄悄丢监督；不丢窗口、不重采样|
|配置开关|render_depth_detach/normalize_by_mean/use_alpha_mask均可显式设置，默认全False；weight=.1、keep_fraction=.3|正式配方锁定这些默认值；不得用对照开关悄悄改变训练|

没有引入深度平滑、其他深度Loss、自动Loss重加权或AnySplat的高Loss样本跳过逻辑。原有深度蒸馏0.1与相机蒸馏10等设置保留，二者与新增的渲染一致性不同。

## 历史回渲：S2Tok思想的适配

参考[S2Tok §3.5 Rendering Loss](https://arxiv.org/html/2610.08978v1#S3.SS5)：累积场景同时监督新、旧观测。这里只借鉴历史视角持续监督；不是其未公开训练代码精确复现。没有复制其尺度归一化、depth L1、Admission/SCST或额外solo重建Loss；保留用户指定的SSIM与AnySplat MSE配方。

以下视图序号使用1开始：

|场景|RGB监督|Depth Consistency|全局Context Mask|
|---|---|---|---|
|Scene1，仅Context1|Context1|Context1|首帧已有local mask，保留原先不重复全局监督的处理|
|Scene2，更新历史且追加Context2|Context1、Context2、Novel1、Novel2|Context1、Context2|Context1（新增历史）、Context2（原有当前）|

RGB L1、SSIM与计划LPIPS各自都在五个等分辨率有效对上等权均值；Depth MSE在三个Context对上等权均值。**删除history_context_weight，不另加历史Loss系数。** 原Online Scene1渲染保留，历史回渲单独读取更新后的Scene2；不能反向替换已发出的Online预测。

历史和当前全局Context Mask复用global_mask_loss，在上表两个非重复全局对上聚合BCE、Dice。每个prefix t只使用该prefix已匹配GT的ID→word mapping。首帧local已覆盖，不额外重复计算一次全局Mask以改变旧语义权重。Novel全局Mask与原local/class/ExplicitID监督保持原权重。

Mask renderer的GS/view/K均detach；membership与理解参数可训练。Mask不能更新GS、相机、深度、重建或OME。CPU检查整个global Context损失的隔离，GPU对包含新增历史Mask的完整理解目标检查全部重建/学生/OME参数梯度为零。重建RGB/Depth不能通过路由更新对象或身份参数。

## 相机与其余不变项

本版训练与默认评测共用render_cameras_from_auxiliary：Context、Novel均为当前学生预测相机/K；训练不再读取GT位姿或GT内参。Novel RGB只进入独立backbone-only、no_grad辅助定位，不能生成GS/对象/ID/OME/场景历史。独立辅助预测在Context训练图建立前执行，保存并恢复backbone的cache引用、train/eval模式与Python/NumPy/Torch RNG。辅助相机不反传，保留原Context回渲及蒸馏对学生相机/深度头的监督，不新增Loss或Loss权重。

默认评测与训练共用Context-first/Novel-after camera-only分支；相机估计使用Novel RGB但不调用Novel model.step。重新核对重复Context的相对pose和内参；一致时直接scale=1，包括静止/纯旋转导致有符号均值为零的情形。记录pose/K最大误差。若重复Context的pose或K不一致则直接失败，不以另一种尺度拟合静默继续。预检要求本版真实数据重复Context一致并取scale1。

GT-Aligned评测入口保留：`evaluate.py --camera-protocol gt_aligned`，默认输出run_gt_aligned；预测相机默认输出run，防止互相覆盖。内部evaluate同样支持camera_protocol='gt_aligned'。两入口复用同一场景生成和v4指标代码，1860官方窗口、All6主范围和Online/FinalScene不变。评测入口准备好，本轮只启动用户请求的训练流程，不额外提交1860整套评测作业。

其余保持：1024×16/帧；ExplicitID固定NEW阈值0.18864953517913818及原ID损失；GS-aware双向OME；2Context+2Novel、8337训练窗口、4epoch/4172步、8卡全局batch8；同一数据manifest、1625内部验证与1860评测样本；原优化器/学习率/正则/蒸馏设置；默认关闭TensorBoard。

## GPU门禁及启动顺序

`preflight_then_train.sbatch`申请同一节点8张4090，依次执行：3步真实训练preflight（计划步0/1400/2100覆盖LPIPS开启阶段）→ verify_preflight.py生成真实GPU报告与验收JSON → fresh正式4epoch训练。预检不通过或报告校验失败，set -e与训练入口双重阻止正式训练；不自动改权重或降低预算。正式训练不继承3步短测权重。

预检逐rank核对：原教师无梯度、对象初始化及身份头更新；动态Q=ns+2且无Fallback；五RGB/三Depth/两全局Mask对；完整理解梯度隔离；detach=False参考端梯度；深度原始/0.1加权Loss及geometry_head梯度探针、各模块梯度和clip前总范数；历史回渲；GS-aware契约；改变未来Context时首帧输出不变；串并行cache一致；两类评测相机入口与scale1；checkpoint/optimizer roundtrip；LPIPS阶段峰值allocated/reserved显存。报告记录实际值，不用人工捏造的规模阈值代替检查。

按工作区约定，提交后只做一次调度接收核对，不等待GPU结果轮询。尚未生成GPU验收收据时不得声称GPU通过或正式训练已开始；用户通知完成后再核对。这个先验证再训练的序列在作业内执行，GPU报告先于正式训练生成。


## 2026-12-06 v3：相机统一及验证

这是89467的fresh replacement，不从旧checkpoint恢复。使用已由89496验证的逐帧Context前端SequentialFrontModel，保留完整student camera KV图及原ID/OME/loss逐帧顺序；训练与评测均以同样的逐帧相机缓存顺序生成Context，不引入TBPTT、历史采样或LPIPS实现变化。

新增PREDCAM_CPU_VALIDATION.json覆盖完整训练step在GT c2w/K填NaN时不变、相机cache/train模式/RNG恢复、Novel RGB不影响Context GS/Token、训练评测相机/K一致、Mask梯度隔离及原5RGB/3Depth/2GlobalMask配方。

GPU preflight在8个rank上增加TRAIN_EVAL_CAMERAS：GT相机/K填NaN后Loss有限，训练相机与默认评测相机/K一致，scale1且任务场景不变。保留真实3更新、LPIPS阶段、语义梯度隔离、学生camera/depth RGB梯度、OME梯度、缓存/因果及checkpoint roundtrip；verify_preflight.py全部通过才启动正式4epoch/4172更新。

本版仍是AnySplat-style的因果StreamVGGT适配，不替换为AnySplat模型；AnySplat官方只训练Context自回渲，本版按既定配方保留历史回渲及Novel监督。训练仍2Context+2Novel，正式v4评测2Context+4Novel；统一相机来源/生成路径，不声称两种长度分布完全相同。

TensorBoard由训练rank0直接写入本目录tensorboard/run，不依赖后台JSONL桥接。已有6124界面注册独立v3 run。
