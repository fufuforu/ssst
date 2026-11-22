> 2026-11-22 协议修正：主评测直接沿用历史SIU3R官方协议及B0历史Epoch4分数；文中此前float RGB/raw米制深度方案降为诊断，正式表格不与其混用。训练与模型不变。

# B1 / B2具体方法

实现：`sprecon/allocation.py`、`sprecon/model.py`，统一使用1024×64=65,536 GS；B0路径不安装新模块。

## 共同的Superpoint-stratified初始化（H1）

现有SAM/预测pointmap管线产生融合点和精确所属ID。每区使用既定label-voxel后有效点，另剔除精确重复XYZ。先各分配1 token，其余按sqrt(P)最大余数确定性分配，同余时按区ID；容量不足时先将剩余预算重新分配到仍有未用点的区。只有全场独特点不足1024时才按同一权重确定性补重复，记录比例。这样避免不必要地在小区重复大量anchor，同时严格满足总量。

每区内FPS，返回anchor索引和所属superpoint、区center/radius/query、局部点索引。若分配器独立收到>1024区，使用区中心空间FPS选择恰好1024个区，记录未覆盖区及点数；不做无几何证据的跨深度合并。此为边界预算选择，不能保证所有小区被保留。正常上游上限512，此情况频率应为零；超过原管线上限会明确失败，不默默换另一套算法。

Anchor radius保留全anchor第6近邻半径与[.01ell,.3ell]裁剪规则。RGB/visual来自该融合点的确定性代表源像素；额外聚合特征用同一source-to-point映射从冻结VGGT四层2048维采样，经过独立LN/Linear2048→256，再复用原SuperpointQueryInitializer。其point encoder、geometry-aware pooling及center/radius编码都可训练，不与理解投影共享梯度。

B1/B2的token初始化均为原learned embedding + 原位置/半径/RGB MLP + 原visual投影 + Linear256→2048(superpoint query)。新增投影采用正常非零初始化，以便第一步即可向池化传播梯度。共同模块在保存/恢复RNG的独立CPU随机域内相同初始化；不改变原seed42模型权重和训练RNG。B1完全保留原始`a+r*raw` Child位置头。

## B2 Local Support Generation（H2）

对每anchor，从初始化归属的同一超点内取最近K=16个去重有效点。不足K只作带mask padding，不把padding当真实点。点特征复用共同邻域编码输出。

原始模型没有独立child query：新机制从parent decoder token线性生成64个16维评分query，加入所属256维superpoint query的投影；支持点key来自其256维点特征和anchor相对坐标。dot-product / sqrt(16)后masked softmax得到beta。支持中心为局部点凸组合，空间坐标取预测点，不是训练GT。

令L=clamp(max有效支持距离, min=.1r, max=2r)。支持置信度由Context候选conf的经验百分位获得，rho=min(有效支持数/8,1)×平均置信百分位。残差逐坐标为：

`epsilon = L*(1-.75*rho)*tanh(raw_xyz)`。

最终`x=sum(beta*p)+epsilon`。可靠支持残差更小，低可靠支持放宽；所有正常支持都有非学习的有限上界。少于3个去重点或支持完全重合时才使用`a+2r*tanh(raw_xyz)`受控后备。没有学习的自由gate，没有无界旁路，权重不能通过任意坐标逆变换取消支持约束。

第一版仍可能在局部支持本身跨表面时插值错误，也可能压缩未观测几何。残差给出有限的离开观测点空间；是否足以重建遮挡部分，必须看Novel RGB/Depth及child extent分布，不凭设计宣称解决。

只改中心。原scale/rotation、SH1/opacity、外观memory、几何到外观连接、Renderer、loss全部保留。额外评分参数是生成机制本身，不额外增加token或GS。

## 作用检验

CPU覆盖分配边界、精确预算、同区归属、确定性、复用池化所有关键参数梯度、支持扰动、有限残差、padding/后备及B1/B2共有初始权重逐值相同。真实GPU smoke检查所有新增参数非零有限梯度和更新、输入支持平移产生中心位移、后备不占绝大多数、65,536GS和RGB渲染有限、理解/重建梯度隔离。评测记录全部窗口的fallback、residual、支持extent、child extent及上界违例；预先固定前六窗口保存真实RGB/depth和点/anchor/support/child输出。不使用人工图像充当结果。
