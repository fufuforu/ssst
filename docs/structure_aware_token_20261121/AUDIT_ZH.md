# Phase 0：真实架构审计

本轮以 fresh4 运行封存源码为准：`experiments/base4_surface_constraints_20261119_v3_weakdiag8_rtx/model_code/`，不把工作树其他重建模型误当作此 checkpoint。源 checkpoint 是 `experiments/qpanchor1_instok_numericfix_20261102_v4/adapted/train/checkpoint_final_live.pt`，SHA256 `b94408a7289dbaf0c490490411c3881fbbc26dde50075b26c8368425c03036fa`，4 epoch / 4172 updates。

## 数据流与修改位置

|环节|封存目录内文件/函数|实际行为|
|---|---|---|
|VGGT特征与几何|`tokengs/models/instok_metric_omega.py:MetricOmega.forward` / `FrozenMetricOmega`|Context RGB与已知K；512输入；4/11/17/23层2048维特征；预测camera/depth/conf；由深度与K反投影得到pointmap；不是直接使用官方point head|
|Anchor初始化|`tokengs/models/dual_stream_initialization.py:seed_anchors`|confidence 20%分位过滤；48×48格最高置信候选；确定性FPS 1024；第6近邻距离，裁剪到[.01 ell,.3 ell]|
|单位和视觉初始化|`native_scannet/anchor_geometry.py:make_seed`|public中心/半径乘4转native；FPS源像素采样4层融合视觉特征；拒绝重复源像素|
|Token初始化|同文件 `AnchoredQuerySplat._forward_decoder_tokens`|learned token + 归一中心/半径/RGB的MLP + sampled visual LN/Linear；前置eye token；12层几何decoder|
|Child Query/Head|同文件 `_decode_partial_gaussians_at`|每个2048维parent直接Linear到64×10；不是64个独立learned child query；每child XYZ3/scale3/quat4|
|外观|`third_party/native_querysplat/scripts/models/querysplat.py:forward_decoder`|复用更新后的几何token，加learned color token，6层外观decoder读RGB/Plücker memory，SH1＋opacity；post_detach_query=False|
|Renderer/Loss|`tokengs/rendering/sh1.py:SH1Renderer`；`native_scannet/core.py:ssim_loss`；`tokengs/models/qp_anchor_joint4.py`|全K、SH1、统一public=.15单位/米；GT camera仅用于渲染监督/评测|

## Q0.1：实际位置公式

`pos = mu[:,:,None,:] + radius[:,:,None,None] * raw[...,:3].float()`。
即 native μ_child = a + r d，d无界。原native Head的XYZ非线性和z_offset不参与这条anchored位置路径。native的position/scale最终乘.25转public。

## Q0.2：已有状态与区别

已有中心、标量半径、RGB/visual内容与隐式Token；64个Child共享parent特征和radius。当前 checkpoint 安装 `dynamic=False`，anchor中心/半径固定。单个GS的scale为exp截断激活，rotation为归一化四元数，它们控制单GS形状，不控制同parent其他Child中心。

当前路径没有Token级方向R、三轴支持s、局部协方差或表面类别状态参与Child中心生成。不能据此推断自由Decoder不能隐式学习结构。

## Q0.3：是否功能等价

审计的fresh4调用链没有等价模块。仓库另有 `locusgs_recon`、`anchor_ray_geometric_bias` 等中心/半径约束或射线attention机制，以及dynamic anchor分支；这些不等于当前checkpoint中的共享R/s有界Child中心生成，不启用、不重复修改。结论限本checkpoint实际调用链，不宣称整个仓库/文献不存在相似方法。

## Q0.4：权重与监督兼容性

先对 `core.reconstruction.` 子树去前缀并strict加载原模型，再安装可选模块，保留旧参数名；B0不新增模块，B1/B2新增MLP末层零初始化。CPU真实strict加载收据见CPU_CHECKPOINT.json；GPU中心/渲染等价性和后续更新见作业生成的VALIDATION.json，未执行前标PENDING。

历史训练并非严格只有RGB：除L1/.2 SSIM/渐增LPIPS，还包括visibility、早期预测点云Chamfer和opacity项。新实验三组统一只用末期RGB配方 `L1 + .2 SSIM + .05 LPIPS`，这属于受控续训，不声称完整复刻历史优化目标。无新增GT几何监督。
