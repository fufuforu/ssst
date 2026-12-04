# OME更新版与完整版

本目录独立于89241；不修改或停止原作业。本次只提交更新版。继承源码中的旧README和收据仅为历史材料，本目录EXPERIMENT.json及新验证收据为准。

## 模式

- off：不更新、不筛选、全部追加，用于接口回归。
- update（本次提交）：同Thing全局ID双向更新，关闭error head与筛选，当前1024个token全部追加。两帧2048token/32768高斯保持不变。
- full（实现但不提交）：同样更新，加误差预测和选择性追加。

OTAM仍然读取StreamVGGT直接图像特征；membership仍按anchor源像素特征与对象query计算，再广播children。本次不加入membership消融。

## Memory与路由

记录包含空间token、color token、anchor坐标、radius和全局membership通道。取已接受前景通道的最大者作为路由；只对Thing实例ID执行attention。Stuff/void、无对应历史的实例直接保留追加；未观测历史不变。历史和当前两方向均读取更新前的同一对表示，不顺序读写污染。

路由和membership权重detach。attention的key使用membership的log权重，残差同时乘对应token的membership质量，以衰减低置信归属的更新。空间/颜色共享空间attention权重但交换各自的value，分别投影回2048维。加入按当前同ID对归一化的anchor XYZ位置编码，256维attention瓶颈。残差门为0.1*tanh(gate)，初值约0.01，不允许无限放大。保留原anchor坐标/radius，允许GS head通过更新后的token预测变化。

训练先做局部mask/class Hungarian与MOTIP teacher forcing，再用GT身份word建立全局membership，进行memory更新与最终Context/Novel渲染。局部理解监督保持原方式。推理沿用预测类别/可见性过滤和MOTIP身份分配，不读取GT。

## GS解码和隔离

将原GS head公式抽为decode_tokens；未更新时与原公式数值等价。场景从更新后的空间token和color token重新生成高斯，保持父子顺序及membership广播。不把新token追加两次，也不继续渲染旧的高斯副本。

RGB/几何训练OME与重建分支。理解的mask渲染继续detach几何，离散路由不传递理解梯度。OME参数与重建/几何共同clip1，按重建学习率组训练；对象/身份仍共同clip1。

## 完整版误差定义

error head输入当前value、历史attention重建value及绝对差，预测detach的归一化特征重建残差：mean((v-m)^2)/(mean(v^2)+mean(m^2)+1e-6)/2，截到[0,1]。这是特征残差代理，不宣称是RGB、深度或可见性重建误差。MSE权重0.1，目标和输入均detach，仅训练error head。

已有ID当前候选分数>=0.25时追加；每个观测到的已有ID至少保留最高分的一个当前候选。新ID、Stuff和无路由候选全部保留；历史记录不删除。筛选离散detach，color/anchor/radius/membership使用同一索引，防止高斯语义错位。该模式未提交、无学习效果结论。

## 验证和运行

CPU验证：原OTAM/ID回归、双向/颜色信息交换、跨ID隔离、输入不可变、新ID/未观测历史保留、全部追加计数、误差头梯度、选择高低分行为、BF16/FP32类型、GS解码原公式等价与三帧memory/通道对齐。

preflight：8卡各3次完整更新，实际RGB到OME梯度（存在匹配路由时）、教师无梯度、学生头更新、分片checkpoint往返、缓存一致性、8个流式验证窗口。GPU合成合同同时验证update/full，正式作业必须afterok并校验同模式通过收据。

train.sbatch与preflight.sbatch为更新版；train_full.sbatch与preflight_full.sbatch仅准备、不提交。完整版须使用独立full/preflight_full产物与匹配配置的恢复检查，不能从更新版模型忽略新参数直接恢复optimizer。

8337训练窗口，4epoch/4172update/globalbatch8。训练无中途验证；首步、每250步和epoch末保存CPU分片checkpoint；结束执行1625clip验证。Oracle-ID诊断也独立重放OME并重新解码，因此同时包含身份路由对几何更新的影响，不再宣称固定最终场景几何。

GPU适配：单节点8卡，3090/4090/A6000任意节点；训练预算不因排队改变。全部新缓存/临时文件在本目录runtime下。TensorBoard沿用6128服务，新曲线ome_update/run；不停止原服务。
