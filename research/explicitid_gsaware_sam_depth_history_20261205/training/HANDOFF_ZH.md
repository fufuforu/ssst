# 下一版实现：ExplicitID + GS-aware + 纯SAM + Depth/History

状态：代码实现、CPU验证及GitHub发布；**未提交训练或评测作业，未产生本版训练权重或指标**。旧实验源码和作业不变。本目录是新的独立快照，默认从固定官方教师开始fresh训练，不能严格加载旧任务分支checkpoint（删除了fallback Query参数）。

## 模型与Query

保留ExplicitID新基线、GS-aware双向OME、每帧1024个重建Token及每Token16个GS。NEW硬阈值在训练前固定为0.18864953517913818，不安排训练后校准；损失仍学习NEW概率，硬阈值不参与反向传播。

对象分支现在每帧Q=实际SAM区域数+2个Stuff；删除 learned `queries/query_pos` 和至少100槽的补位。SAM未覆盖区域的XYZRGB聚类仍用于重建覆盖，新增`point_is_sam`明确来源；这些聚类不生成Thing Query。无SAM区域时只有两个Stuff，禁止回退到聚类Query。真实SAM池化和Stuff种子仍可训练，“纯SAM”指Thing Query的来源，不代表冻结整个对象分支。

逐帧完成注意力后才用无效padding堆叠clip，padding不参与该帧attention、监督或ID历史。SAM源支持的many-to-one监督、A2去重和ExplicitID的旧ID冲突择优保持。

## 新监督

`additional_supervision.py`中渲染深度使用gsplat `RGB+ED`输出，即alpha归一化后的期望相机z深度，不是未归一化深度累积。参考为**当前学生预测的Context深度，detach后双线性缩放到渲染分辨率**；置信度来自固定教师depth confidence，非GT深度。

在每个有效参考深度图中按教师置信度选恰好ceil(30%×有效像素数)，再用渲染alpha>0.05过滤。损失是`mean(((render_depth-reference_depth)/mean(valid_reference_depth))²)`；尺度由参考深度确定，不拟合渲染值。空覆盖返回可微零并明确记录覆盖率，GPU短测必须有有效覆盖；非有限渲染深度/alpha直接失败。仅监督Context，不额外让Novel RGB进入训练backbone。

新增历史Context回渲：对每个prefix t，使用更新后的scene[t]、历史相机j和RGB[j]监督所有j<t。2Context时只有(t=1,j=0)。原先Context0的Online前缀渲染不替换、不受未来更新污染。历史损失为RGB L1+0.2 SSIM+原计划LPIPS；同时约束历史渲染深度。未增加历史语义损失。

新增项：

`L_extra = 0.5 L_history_RGB + 0.1 (L_current_Context_depth + 0.5 L_history_depth)`。

各分项按对应视图/历史对均值聚合。0.1与0.5是本版初始超参数，尚无训练结果证明最优；均在Config中固定并保存checkpoint。新增损失只走重建/学生几何/OME，理解梯度隔离保持；GPU短测新增实际梯度与覆盖检查。

## 评测相机

内部1625和正式SIU3R1860均默认`anysplat_style_existing_causal_student`，沿用刚才89459诊断的实现。仅用两个Context生成GS/对象/ID/OME。生成场景后重置backbone cache，按Context先、Novel后独立遍历RGB，仅保留预测相机和K，不调用Novel model.step，不更新GS/ID/OME。先对齐首相机坐标系，再用Context相对平移的有符号算术均值比缩放辅助平移；退化/非正比例失败，不跳样本或静默改协议。Context相机/K仍用原在线预测值，Novel用辅助预测值。

辅助前向在no_grad/eval下运行，结束清空cache；需要继续在线流时必须另行管理cache。本函数适用于场景生成完后的评测。它不是加载AnySplat权重或替换相机头，而是现有因果学生相机采用AnySplat式评测对齐。它**使用Novel RGB估计相机**，因此相机条件与旧GT-gauge评测不同，不能把变化都归因于模型质量。

正式样本、指标、Online/FinalScene、Context2/Novel4/All6和All6主范围沿用近似S2GS v4。仍非S2GS精确复现。相机接口无GT pose/K参数；GT仅用于评分。只读使用原始完整数据目录，固定pair-list SHA，每帧校验既有数据audit，修复旧组合版评测目录缺少数据路径的问题。

## 使用和验证

真实入口是`source/streamid/train_distilled.py`，Config默认2Context+2Novel、8337训练窗口、4epoch/4172更新、8卡；尚未启动。`preflight.sbatch`、`train.sbatch`、评测目录`evaluate.sbatch`预置4090，未调用sbatch。TensorBoard默认关闭，仅JSONL。

服务器运行前先`/usr/bin/python3 runtime.py prepare_assets.py`，准备本目录LPIPS硬链接/副本并核对SHA；已有资产不删除。提供的作业脚本检查LPIPS和源码哈希，正式训练还必须读取本版成功GPU preflight收据。用户本轮只要求实现并上传，不启动作业。

CPU验证：`validate_cpu.py`保留A2损失/去重/隔离及实际ExplicitID+OME运行路径；`validate_explicit_cpu.py`保留身份因果/冲突/更新/roundtrip；`validate_next_cpu.py`覆盖新Query来源、可变Q/无SAM、新loss梯度/实际train step，以及内部和正式评测相机；对应JSON保存结果。CPU渲染使用解析fixture，**CUDA rasterizer、真实SAM前向、8卡训练与显存尚未验证**。GPU preflight通过后才能宣称GPU可训练。

`source/streamid/tests/`及其他历史辅助训练入口为继承档案，非本版验收入口；本版实际入口和检查以本文为准。运行环境、固定教师、SAM与数据保留服务器绝对路径；GitHub快照不含权重、训练数据或运行缓存。
