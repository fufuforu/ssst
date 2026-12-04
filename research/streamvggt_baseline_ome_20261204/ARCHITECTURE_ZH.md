# 实际架构：以这两套代码为准

## 共同的重建主干

只把2张按时间排序的Context RGB送入模型。原始StreamVGGT的aggregator、原camera/depth/point heads是冻结教师，eval/no_grad；学生camera/depth heads由原头deepcopy，独立参数和camera流式cache，共享冻结的完整native layer tokens。深度与相机有蒸馏和teacher-relative有界参数化；训练中不输入GT K/pose/depth生成场景。

可读：[distilled_backbone.py](baseline/source/streamid/distilled_backbone.py)、[backbone.py](baseline/source/streamid/backbone.py)。学生头接受重建RGB/几何损失和蒸馏梯度；gsplat不提供直接Ks梯度，不把相机内参梯度问题简化成一次torch.stack修复。

重建读取StreamVGGT四层patch特征，通过可训练混合/adapter形成memory。SAM分区和预测几何生成空间cloud，以A2启发的空间池化/分配初始化每帧1024个anchor token，经过12层空间decoder，再经独立RGB/ray条件颜色decoder得到color token。每个父token生成16个SH1高斯，单帧16384个、两帧32768个。anchor选择离散detach，选定source坐标可微重算。

可读：[spatial.py](baseline/source/streamid/spatial.py)、[reconstruction.py](baseline/source/streamid/reconstruction.py)。

## 共同的OTAM/理解分支

冻结StreamVGGT四层patch特征各自做无参数LayerNorm再均值，经adapter形成每帧1369个图像patch memory。对象query主要由同帧SAM超点的独立256维邻域/局部形状池化初始化，再投影2048维；3D中心/半径生成独立query位置。加2个learned Stuff seed，不足100时补learned fallback；所有超点保留，max512。不同帧独立解码，变长输出在解码后padding，query_valid排除无效项。

对象query与图像memory交互，经cross/self attention和FFN更新。Class Head输出20类+no-object。membership另一侧是在anchor原source像素采样的图像adapter特征，和更新后的对象query投影/归一化后点积，带温度、void和no-object门；结果在query维softmax后广播16个children。不是用重建decoder输出的anchor token来算membership，也不是完整复现旧A2的child特征/图像lift融合。

可读：[objects.py](baseline/source/streamid/objects.py)。

MOTIP使用2048→256投影、TrajectoryModeling和实际IDDecoder读取历史对象特征/时间/ID。训练在局部渲染mask与GT Hungarian匹配后，把Thing GT实例映射成clip一致随机word；第二帧监督已有ID或NEW，第一帧不计算ID loss。推理自由运行：预测类别/置信度/可见面积过滤，再对已有word+NEW做Hungarian分配，不使用GT实例。历史Thing对象特征/ID记录不等于场景空间token memory。

可读：[identity.py](baseline/source/streamid/identity.py)、[losses.py](baseline/source/streamid/losses.py)、[model.py](baseline/source/streamid/model.py)。

## 基线场景

每帧生成后冻结该帧高斯/通道。全局对象ID把membership路由到共同身份通道，scene()拼接历史帧。没有同对象空间token融合、残差误差头或选择性扩展。

## OME更新版场景

保持上述OTAM完全不变。记录空间token、color token、anchor、radius和全局membership通道。当前和历史以已接受前景通道argmax分组，仅Thing全局ID参与attention；Stuff/void不参加同ID更新。

同ID的两个方向都读取更新前的当前/历史对，避免顺序更新污染：当前query读历史key/value，历史query读当前key/value。使用256维单头cross attention、按同ID对归一化的XYZ位置编码；空间和颜色分别交换各自的value，共享空间attention权重。membership对key加入log权重，残差再乘各token的membership质量；路由和权重detach。空间/颜色各有0.1*tanh(gate)残差门，初始更新幅度约0.01倍投影消息。

已更新历史记录替换原记录；新对象和未观测历史保留。update模式保留全部当前候选，每帧仍1024token。最终从更新后的空间token和color token重新解码geometry/appearance heads，anchor位置/radius及membership元数据保持对应。不是更新token却继续渲染旧高斯副本。

可读：[ome.py](ome_update/source/streamid/ome.py)、[重解码](ome_update/source/streamid/reconstruction.py)、[推理接入](ome_update/source/streamid/model.py)。

## 梯度与训练路由

局部分类/mask和MOTIP损失保持原方式。训练场景的OME路由使用匹配后的GT word（teacher forcing），最终Context/Novel重建从该memory渲染；推理使用预测身份。GT word只供训练路由，不作为推理输入。RGB损失可以训练OME、重建和学生几何头；理解mask损失继续detach高斯几何，离散路由不向对象/身份分支传播RGB梯度。

OME加入重建参数组并与重建/学生头共同clip norm1；Objects/Identity仍共同clip norm1。几何头LR是任务头0.1倍，维持A2式warmup/cosine、延后LPIPS和已有正则。

可读：[training.py](ome_update/source/streamid/training.py)、[recipe.py](ome_update/source/streamid/recipe.py)。

## full模式：已实现，尚未提交训练

full沿用同样更新，额外误差头输入detach的当前value v、历史attention重建value m及绝对差，目标是mean((v-m)^2)/(mean(v^2)+mean(m^2)+eps)/2，截到[0,1]。这是特征残差代理，不是RGB/深度误差。MSE权重0.1，仅训练error head，不回传目标特征。

只对已存在ID的当前候选按分数>=0.25选择追加，每个观测到的已有ID至少保留最高分的一个；新ID、Stuff和无路由候选全部保留，历史不删除。token/color/anchor/radius/channel一起索引。该模式的行为测试不证明选择策略的学习效果，也不与当前update实验混为一谈。
