# Reconstruction-guided Object Understanding：U系列

独立根 `/space/mawb/reconstruction_guided_understanding_20261208_retry2`。不引入Object-aware Retokenization；不修改其任何目录、作业或资源请求。不做额外Oracle实验。已有RIA结论来自正式完成的报告，本轮不重跑RIA。

## 共同起点、冻结与公平对照

所有U组从89557 step4172正式模型加载，随后严格载入RIA **B0c** 独立Explicit ID最终权重，不加载B1/B2/B3。基线模型SHA256为`3c14205e702b505b73db0ea6348ed6ab9db0090fe333581dc61ebd1d9574a062`；B0c SHA和完整来源见reference/RIA_TRAIN_COMPLETE.json与validation/ASSETS.json。B0c原件`/space/mawb/ria_20261207_retry1/checkpoints/B0c.pt`保留，新任务内独立只读副本为`reference/B0c.pt`。

冻结StreamVGGT teacher与student、相机/深度、Spatial Token重建、Gaussian Decoder、原GS-aware双向OME及其GaussianGroupEncoder、B0c Explicit ID。四组共同解冻且仅解冻原`objects.layers.*`（四层Object Query Decoder）、`classifier.*`、`anchor_projection.*`、`object_projection.*`与原Membership的`logit_scale`。原SAM/superpoint初始化、视觉适配、superpoint pooling、Stuff seed均冻结。U1/U2/U3另解冻对应新增模块。原模块范围、初始权重、数据、优化器、学习率、梯度裁剪、采样与训练预算完全一致；U0承担理解分支继续训练公平对照。新增参数容量差异披露，不额外添加未授权容量消融。

训练使用原8337窗口、2Context+2Novel、4epoch、seed42、8rank每rank一个窗口、global batch8、原DistributedSampler补齐方式，共4172更新/组。AdamW：lr1e-4、betas(.9,.95)、eps1e-8、矩阵weight_decay.05/其他0，原5% warmup+cosine计划，8rank平均梯度后裁剪1。ZeRO-1仅分片optimizer；每500步/epoch边界原子提交trainable Objects+每rank optimizer/RNG，成功提交后才删除本组旧恢复点。正式最终权重及冻结摘要/8rank一致性收据完整保留。恢复沿原step/epoch/offset/optimizer/RNG，不重置预算。

## 原监督与因果训练

历史输入完全来自预测：第一帧RGB通过当前组理解分支、原筛选与冻结B0c身份关联产生预测ID/channels，原OME更新形成scene_records；第二帧理解读取这个**上一时刻**历史。训练历史也不使用GT ID、GT mask、GT相机或GT深度。离散历史状态detach，不引入新的跨帧可导历史缓存；原BPTT中的学生相机/重建被冻结。每组都使用相同因果训练路径，包括U0。

训练监督仍采用原A2 source-supported many-to-one（support_purity=.5）分类、实例均衡BCE/Dice、独立Stuff监督及冻结Explicit ID原Loss；系数lambda_cls=.2、lambda_mask=.5、lambda_id=.1不变。保留原Novel2全局mask和prefix1→Context0/1的global mask监督、原权重与GT词表映射。监督侧GT映射只用于loss渲染，不写回被后续理解读取的scene_records。

U3新增Query使用其**当前观测支持像素**接受同一source-supported匹配：历史mask选择当前点支持，GT仅在既有frame_loss读取当前support对应类别/实例。显式`query_indices`把superpoint组映射到真实Query位置，保留原Stuff槽位。没有借用历史GT或无条件继承ID，没有Hungarian备用匹配，没有新增几何/对比/bbox/蒸馏Loss。

RGB/SSIM/LPIPS、深度、相机蒸馏、opacity和几何Loss在本次冻结范围下对可训练理解参数为常数，因为原isolate_understanding和OME离散路由保持。训练不为这些常数构建无效反向图，也不人为打通RGB梯度改变原算法；保留2Novel辅助相机遍历与有梯度的Novel mask监督。评测仍真实报告重建指标，以观察理解分配经冻结OME路由产生的间接影响。

## U0–U3模块

**U0**：原A2理解+B0c ID，以上统一范围继续训练，无新增历史模块。其初始两帧RGB推理必须与原Model+B0c逐位一致。

**U1 Refinement**：保留所有当前SAM/XYZRGB superpoint和Stuff数量。当前Query经原四层Decoder后、Class/Membership之前查询历史scene_records的Spatial Tokens。token的2048→256投影与冻结OME GroupEncoder输出投影、公共scene_frame位置编码相加，形成history key/value；当前Query2048→256作query。attention使用query·key/√256减场景尺度归一化距离bias，输出投影为2048维零初始化残差。Query中心来自当前superpoint；历史坐标来自实际Child GS元数据。Stuff残差禁用。第一帧无历史直接走原路径。

**U2 Completion**：使用原Renderer将**上一时刻**scene_records解码的历史GS及预测ID独立channels在当前预测相机/K下回渲；没有当前帧OME更新结果。历史soft masks乘联合alpha、预测log-depth一致性、RGB一致性与teacher confidence相对权重，构成软可靠性。只使用软支持面积至少16像素的历史实例，缺乏证据时不补全，不将遮挡或误差直接作为负标签。

将历史soft mask采样到当前1024 anchors；以当前Query与历史物体级Token特征相似度、当前初步Membership覆盖选择可辅助的历史范围。2×tanh的可学习零初始化门控制Membership logit残差，历史信息只是bounded软修正，绝不覆盖当前预测或充当硬label。Stuff保持原Membership。当前RGB及预测几何始终保留，误差过滤是保守代理，不能保证历史深度误差已被消除。

**U3 Generation**：在原SAM Query初始化后、四层Decoder之前，增加最多16个历史引导Query。候选历史物体需在当前预测视角有软支持，并至少命中8个当前source点；与单个观测superpoint支持IoU>0.7时不重复生成。截取最多256个支持像素作为当前source provenance。新Query由历史物体Token加当前支持下的图像patch表征共同生成，接入同一Decoder与Query间self-attention，原观测Query继续负责新物体。其位置由当前支持点计算，不额外维护历史Query/Token池。

生成Query不继承历史ID；必须重新通过原分类/no-object、当前GS mask可见性、class-aware NMS、A2竞争面积裁剪、冻结B0c NEW/冲突分配。历史不可见时不生成；两类Query之间的竞争真实保留，可能有负面影响，不能只报告新增候选数。首帧U3无历史，数量与输出和U0完全一致。

## 场景记忆与空间状态

唯一持久空间历史为原model.scene_records；原ObjectMemory仅保留原语义ID状态。当前frame派生的token投影、soft render和物体聚合只在该帧计算时存在，随后清空引用。无重复历史Token存储、无另建EMA、无历史GS复制缓存。原重建/A2初始化/Decoder/OME算法均保留；源变化仅objects.py的预预测hooks和losses.py的显式source→Query映射，新增模块在独立文件。外部资产只读，所有写入、临时目录、缓存均在新根下。

## 验证与运行

CPU测试包括无历史逐位相同、零初始化残差、缺可见支持回退、梯度存在且旧Token不受梯度、U3真实生成和新增模块反向、当前source映射与原Loss等价、Stuff位置和不继承ID。GPU门禁逐rank检查原U0+B0c两帧精确重放、所有组首帧一致、causal记录、query映射和原Renderer；随后每组分别从共同初始化跑三步真实训练、原冻结参数无grad/哈希不变、Decoder/Class/Membership/新模块更新、checkpoint回读和RGB-only自由推理。门禁全部通过才训练。

正式训练与预检独立：绝不把三步预检权重作为正式起点。源码/配置/参考收据预先封存，每个stage校验。作业提交后只一次有界接收核对，不等待GPU门禁或训练进展。真实失败先保留现场，再独立修复，不靠放宽断言通过。

## 评测和结果解释

原1860 ScanNet窗口、2Context+4Novel，原因果预测相机，不读GT几何，FP32、确定性推理与CUBLAS_WORKSPACE_CONFIG=:4096:8。按用户追加指令，资源范围为A6000/3090/4090，一个作业由调度器择可用单节点8卡，四组在同一个8GPU分配内顺序运行，硬件内部一致，保持低优先级；不修改或干预Retokenization原作业。每组独立进程加载一个模型，不把多组头共同驻留计入某组显存。

报告Online/Final的Context2/Novel4/All6：原float PSNR/SSIM、LPIPS(VGG net-lin v0.1)、mIoU、T-mIoU、T-SR。LPIPS使用SHA固定的本地VGG16和LPIPS线性权重，缓存硬链接避免重复大权重磁盘占用。Novel RGB仅用于原独立辅助相机与评分，任务场景仅来自Context。

局部诊断在完成RGB预测后进行：GT候选召回（所有有效Thing Query中类别正确且Mask IoU≥.5）、NMS/竞争后的GT召回/遗漏、source-positive类别准确率和Mask IoU、每GT最佳Mask IoU、保留Query中的可靠比例、可靠重复候选碎片化、单预测覆盖多个GT的误合并。U3另报generated数量、source-positive/可靠数量、只有新增Query召回的GT数量；不得把额外候选或ID改变单独视作成功。

身份沿RIA定义，可靠当前Query+纯净历史候选，Existing/NEW P/R与unknown、missing-history、冲突来源分别保留；当前理解变化会改变候选和分母，不假装U组存在RIA那样固定候选可比性。完整trace与逐窗JSON保留。性能在关闭诊断回调、相同warmup和SAM LRU清理策略下单独运行真实两Context step，CUDA同步测时、allocated/reserved峰值与参数量；没有第二套历史缓存。

主要比较U1−U0、U2−U1、U3−U2，按物理scene前缀做配对bootstrap；只有局部分类/Mask/召回/可靠性证据一致改善，才支持“直接辅助当前理解”。单seed、两Context，不推断长期遮挡或多次历史反馈。负面结果、误合并和碎片化代价完整报告，不在1860上调参。

## RIA清理

清理授权针对B1/B2/B3。先验证B0c独立checkpoint严格加载，并复制至本实验；每个联合恢复文件的B0c参数、optimizer及各rank RNG单独导出和回读验证后，才删除联合文件。原B0/B0c最终权重与依赖、B0/B0c预测、所有诊断trace/逐窗JSON、汇总/报告/配置/验证和已发布源码均保留。仅删除明确B1/B2/B3的最终权重和逐窗预测，以及已导出B0c的冗余联合恢复文件。

实际删除11211个文件，净逻辑释放3,064,627,183字节（约2.85GiB）；逐文件路径、SHA、删除原因、磁盘allocated字节和B0c导出路径见cleanup/RIA_CLEANUP.json。用途不明的旧v1缓存/发布克隆和混合trace保留。原run/RESUME.json不再用于四组训练恢复；B0c独立恢复目录已在原根CLEANUP_20261208.json明确记录。

## 交付

GitHub独立分支`research/reconstruction-guided-understanding-20261208`，目录`research/reconstruction_guided_understanding_20261208_v1`。发布代码、协议、参考来源、验证、清理收据、作业状态、最终聚合结果和中文交接。服务器保留原始trace/checkpoint/optimizer/RNG/日志；不上传权重、环境、数据或大量逐窗文件。训练评测最终结果须由完成收据确认，本次提交状态不冒称实验完成。

性能测量补充：LPIPS网络在评分时驻留GPU，真实step测时前转到CPU并释放输出引用，不把评测感知网络显存算作部署理解模块开销。各组均执行同样流程。

## 90092启动竞争修复

90092在18节点8×4090完成全部真实RGB runtime门禁，U0两帧与原B0c精确一致；U0三步预检启动时rank0写STARTED先于慢rank检查，rank1/4误判旧中断。没有正式训练或可记录的预检更新。独立retry1只修复分布式启动状态：rank0统一快照fresh/resume/complete/error并广播，所有rank共享同一判断；仍拒绝真实STARTED但缺恢复的旧运行。模型源码、Loss、预算、资源3090/4090不变。原runtime收据在reference/failed_90092保存，新目录仍重新做完整GPU门禁。
