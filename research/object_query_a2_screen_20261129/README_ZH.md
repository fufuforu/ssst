# 冻结 A2 的 Object Query 短筛选与原生重建流式版本

日期：2026-11-29。用户已选择“加载并冻结 A2，先筛选理解分支”，并明确授权停止旧 B2。旧作业 88226 已取消；旧实验中实际找到的两个 V3 推理场景状态已删除，共16,302,446字节。旧 B2 尚未保存 checkpoint，V3/V4 两步探针没有训练模型权重可删。保留源码、日志、A2 基线与 VGGT/SAM 资产。见 CLEANUP.json。

## 先回答如何快速比较

比较完整三套理解机制，而不只比较 Query 初始化：V4 的 Token→Query softmax、16个子GS共享父Token概率也属于它的方案差异。

| 方案 | 保持的核心机制 |
| --- | --- |
| B2 | SAM/超点候选，Affinity/Hungarian 匹配，GRU 融合，学习 Birth |
| V3 | 历史+Proposal统一Decoder，历史身份继承、可见性门控、学习Birth、TALA监督 |
| V4 | 100个学习槽位持续更新，Token级softmax关联，子GS继承概率，槽位监督绑定 |

采用64个训练窗口/64个不同基础场景，24个验证窗口/24个不同基础场景。训练/验证按 ScanNet `sceneXXXX` 分组完全分离；原四帧和三个 Target 的顺序、RGB/K/GT监督协议不变。24个验证窗口有72个有效Novel视角。此验证集用于筛选，不是选择后的独立最终测试集。

每版两个种子42/43，每种子128次更新、每次一个四帧完整BPTT窗口、恒定AdamW学习率1e-4、foreach=False。原1043步理解warmup在该控制实验中改为1步；三版统一。B2监督bootstrap按128步预算缩放，并在末段关闭；没有GT干预推理接纳。保留原理解目标及其梯度链，不比较定义不同的原始loss数值。

重建和共同图像特征一次生成、固定并缓存，六个短训臂使用相同文件。缓存来自已完成4172步的A2重建、冻结VGGT/SAM与冻结A2图像语义特征模块；所有新Object Query、分类、Mask、语义GRU等任务头重新初始化，不加载旧B2/V3/V4权重。

三版共用完整2048维原生Spatial Token。V4的理解投影输入随之从256适配到2048；理解内部仍为256维。没有截取原生特征前256维。共同分类/Mask/语义GRU/身份头和2048→256投影在相同种子下逐字节哈希一致，已在提交前用真实配置CPU构造核实，GPU子进程会再次比对。可训练参数：B2 2,429,591；V3 3,857,494；V4 3,609,172。

第0/64/128步在同一留出集评价；另记录8个训练窗口的拟合指标，帮助区分“短预算没学会”和“泛化差”。最终排名固定使用128步结果，避免各版本挑不同的最优验证时刻。

## 评价与决策

- 当前/Novel：class-aware AP25/AP50、PQ、mIoU。最终四帧场景分别渲染全部4个Context和3个有效Target，按多视图场景对象评价，不把每帧同一实例当作不同对象。
- 流式：新对象发现Precision/Recall、已发现对象覆盖率、重复Birth、ID切换及有效身份比较次数。未检测到对象时身份一致性为未定义，不能算满分。发现Recall的分母是“当前可见且尚未有效发现”的机会数；唯一对象覆盖率另列。
- 工程：真实更新耗时中位数、可训练参数、GPU峰值显存、历史Query更新幅度和各类型Spatial Token接纳比例。关闭Admission后，出现的各类型均100%接纳，另显式记录 `admission/enabled=0`；不伪造几何novelty指标。
- 排名先用两个种子的Novel PQ均值，再用Novel AP50、Current PQ打破平局；同时完整报告发现/重复/身份指标供判断。对前两名额外做2000次配对场景bootstrap。只有差距≥1个PQ点、两个种子排名一致、配对区间下界>0、有效实例发现及AP50均非零，才标记短筛选内较明确的排序。
- 差距不明确时仍只给“暂定工程候选”，不宣称谁最终最好，也不因短训质量差否定方案或删除其他方案。

## 真正恢复的 A2 重建路径

严格加载A2的 `B1/train/checkpoint_final_live.pt`；检查4172步完成记录、任务state-dict全部键和形状，记录SHA256。保留12层原生几何Decoder、6层颜色Decoder、VGGT多层可学习混合、原生eye token、RGB patch与Plücker ray颜色K/V、原生几何及SH/opacity激活。1024个槽位从原训练4096槽位的前1024行裁取；16子GS头不变。没有用随机重建权重替代加载失败。

输入是因果的“前一帧+当前帧”；首帧重复自身，不读未来RGB。冻结VGGT预测相对位姿并串接到首帧场景坐标；只用当前帧支持点初始化新的1024个Spatial Tokens。GT相机仅用于监督/评价渲染，GT深度仅用于评价指标，不进入生成或接纳。

筛选阶段每帧GS固定，历史GS直接累积，避免重建更新反过来污染三版理解比较。联合版本中历史2048维几何Token持续传播，与新1024个anchor Query共同经过原生Decoder；历史GS每帧重新解码。颜色直接读原生RGB+ray支路，不经过旧256维重建瓶颈、旧相机头或appearance GRU。

Spatial Admission完全不调用，不执行KD-tree冗余判断或Candidate→Persistent几何映射，四帧严格为1024/2048/3072/4096 Tokens、16384/32768/49152/65536 GS。B2/V3的Object Query接纳机制仍各自保留；这与关闭Spatial Admission是两回事。

联合Preflight恢复A2重建目标：RGB L1、原生SSIM、visibility、调度后的Chamfer/opacity与LPIPS。去掉后来新增的相机头pose目标和额外depth目标；数据与四帧前缀/视角协议不变。理解与重建分别clip=1；重建LR1e-5、理解LR1e-4；两步联合阶段使用新的ZeRO AdamW foreach=False优化器。

这是A2模块的流式适配，不声称整条流与离线双Context A2数值等价。因果双帧位姿串接、当前帧分配1024槽位及历史Token传播均需实际评价。首帧必须与同权重原生A2 `forward_decoder` 数值一致；该门禁在缓存第一例就检查，避免跑完短训才发现重建接口错误。

## 优化与安全门禁

旧速度对照88395的B2全流水A/B出现loss不一致，尚未定位根因；不能将之前CPU通过当作GPU等价证明。本实验不调用旧贡献mass快捷路径，也不直接沿用其“已等价”的结论。

本版的主要节省来自：冻结/缓存重建与图像特征一次供六臂复用；复用语义lift已经得到的mass；取消Admission计算；联合流式场景每帧统一解码一次，避免旧candidate/history/full三次Decoder。loss-only视角只计算理解特征，四个current视角保留官方离散组装，默认推理仍完整组装。概率与FP32渲染边界显式转换，梯度保留。LPIPS和SSIM用于损失时复用于指标，首帧Solo复用Current指标；指标GPU→CPU批量传输。

每版种子42先在完全相同的固定输入、固定权重上检查“所有视角离散组装/仅必要视角组装”的loss、全部头梯度、接纳决定、身份和指标，并验证最后帧到首帧语义梯度。失败即阻止该臂和后续联合阶段；不降低阈值掩盖失败。

三版短筛选都完成后，暂定候选自动进入**八卡两次真实联合更新Preflight**，不是正式训练。检查原生A2首帧一致性、四帧重建Token梯度、所有GS保留、几何/颜色Decoder、RGB/ray输入、VGGT混合及SP初始化梯度、多卡参数抽样一致性、优化器首步/第二步显存，并记录完整重建PSNR/SSIM/LPIPS/深度指标和原理解指标。

流式接口见 `screen/online.py:OnlineScene.step(image,k,state)`；只接收当前RGB/K和旧状态。前端独立保留上一张RGB供A2双帧输入；场景状态保存Token、anchor、Query，不保存持久GS。联合Preflight还比较四帧批次与逐帧传状态的结果。CPU覆盖状态序列化与2+2帧续推。

## 文件与执行

- `screen/native.py`：A2严格加载、因果前端、原生流式Decoder。
- `screen/cache.py`：八卡一次生成88个共同重建输入；保留前16训练窗口的原生输入用于联合Preflight。
- `screen/model.py`：三版理解接入、四帧及状态传播、全接纳、原监督复用。
- `screen/train.py` / `metrics.py` / `select.py`：六个短训臂、统一指标及有保留的候选排序。
- `screen/joint.py` / `online.py`：胜出/暂定候选的原生重建联合Preflight和在线接口。
- `reports/CPU_*`：CPU测试及初始化证明。训练臂保留小型理解权重、Adam状态、数据顺序和RNG；联合Preflight不额外保存巨大的完整重建权重。
- `reports/SELECTION.json`、`joint_preflight/COMPLETE.json`、根目录 `COMPLETE.json` 是应检查的结果，FAILED收据及日志保留。当前提交/验证状态以 SUBMISSION.json 为准。

TensorBoard接入原6009服务的 `a2_query_screen/` 子目录。筛选阶段记录真实的冻结重建Current PSNR与全景理解验证指标；联合阶段恢复完整重建指标。没有伪造被省略的重建loss或PSNR。

资源：一个8卡3090/4090作业，缓存八路、六个单卡短训臂并发，最后八卡两步联合Preflight，4小时上限。未经实际GPU结果，不能保证吞吐或显存。没有提交四epoch正式训练。

遵守 `/space/mawb/AGENTS.md`：“提交后只做一次有界状态核对”，随后停止轮询；未得到本轮持续等待指令。运行中不等于GPU验证通过。


实际提交：88398。一次接收核对：`88398|PENDING|3090,4090||(Resources)`。CPU合同测试三版各9项、共享联合损失1项通过；共同初始化核对通过；GPU尚未验证。已停止轮询，未提交正式训练。
