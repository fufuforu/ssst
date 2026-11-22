# B3：局部表面分解与 Child 显式归属

这是独立 B3，不改写 B1/B2。目标是先验证表面分组与 Child 归属，不声称已实现平面、曲面、细长结构的语义识别。1024 Token、每 Token 64 GS、SH1、Renderer、Scale/Rotation/Appearance 分支及原重建损失保持一致。

B3 复用 B2 完全相同的 SAM→预测 Pointmap 超点、有效点、1024 配额、局部 FPS、几何感知池化和 Token 初始化。同一初始化种子构造相同 query/key/structure 参数，额外学习参数为零。K=16，不扩充支持集合。

对每个 Anchor 的同超点局部支持，计算每点最近非重合点距离 d_i。边 (i,k) 满足距离 ≤ 2.5 min(d_i,d_k)，重复位置允许连接，padding 排除；通过确定性最小标签传播得到连通分量。这里仅使用三维距离，没有 GT 几何、目标 RGB 或学习分类头。最多保留 K=16 个分量，不删除小分量或强行合并深度层。

每个非空分量至少分配一个 Child，剩余64预算按 sqrt(有效支持点数) 使用稳定 Largest Remainder 精确分配。每个 Child 的归属来自该分配；softmax 对其他分量严格 mask。分量内以确定性的支持点循环给各 Child 空间角色，加 -2 ||p-seed||² / extent² 的初始覆盖偏置。Child 可以在所属分量内学习重加权，种子不是强制输出点。

中心 = 所属分量内的加权支持中心 + L tanh(raw_xyz)。L 基于分量中心半径、点数与 Context 置信度计算，并使三维残差范数上限 ≤ 最近跨分量支持点间距的20%。可靠性低时保留更大但有界的残差。空、有效点数少于3或严重退化的 Token 使用原B2受控的 anchor+2r*tanh(raw) 后备路径，真实 smoke 中拒绝超过半数 Token 后备。没有学习的自由旁路。

Shape/Rotation 直接复用 native 原激活，从 raw head 一次计算；删除被丢弃的 absolute-position expm1 计算图。该修复已有CPU active-forward 完全相同及梯度证据，不裁剪有效 raw offset、不改损失。B1/B2 的已封存训练源代码不变。

局限：距离邻接无法识别任意相邻多层或语义结构；近距离平行层、非均匀密度、错误点图仍可能合并/过分割；间距界不是连续曲面距离保证。同分量凸组合仍可能穿越弯曲表面。本次不增加二次曲面图表、法线/结构分类或额外几何监督，先以独立 Novel RGB 验证该步骤是否有收益。

主要实现：`sprecon/surface_components.py`。训练结构曲线在 `structure/*`（rank0观测）；标准 `train/*` 按8卡聚合。正式准确率仅使用 `siu3r_epoch4/*`。
