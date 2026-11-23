# B1 4096 Tokens × 8 Child GS

独立 B1 变体：4096 个 Reconstruction Tokens，每个 Token 解码 8 个 GS，总计 32768 GS。原 B1 是 1024×64=65536；本次同时改变 Token 数量与总 GS 数量，不能视为固定 GS 预算下的纯 Token 数消融。

沿用 B1 的 SAM 预测分区、冻结预适配 VGGT 点图及四层视觉特征、点去重、几何感知 Superpoint Pooling、中心/半径编码、残差特征投影与超点内 FPS。每个有效超点至少一个 Token，剩余预算按 sqrt(有效点数) 用容量感知的确定性 Largest Remainder 分配，预算改为4096。点耗尽后确定性循环，记录 repeated_anchor_fraction。通常 superpoint 上限512；超预算回退沿用原空间分散选择，不新增跨深度合并算法。

Anchor 半径沿用六近邻、原场景尺度上下界与坐标变换。Token 位置、learnable embedding 与 appearance embedding 均为4096；不复制1024个训练好的 Token。Decoder 主体深度、宽度、注意力和 Renderer/SH1 不变，geometry 线性头输出80=8×10通道，appearance 线性头输出104=8×13通道；每个 Token 的局部自由中心仍为 `a+r*raw_xyz`，无 B2/B3 支持中心约束。已证实的弃用绝对位置 expm1 计算图从第一步排除，Scale/Rotation 的原激活不变。

理解分支保持 ZERO 初始参数形状与图隔离，仅必要的 Child 分组改为读取实际8个 Child：中间位置/尺度聚合、父 Token 索引、Child feature reshape。原64行语义 Child Embedding保留，仅使用前8行，避免破坏严格 ZERO 理解权重加载；未新增监督。

模型从 seed42 新建重建分支，VGGT加载原冻结适配权重；ZERO checkpoint 仅提供原理解分支初始张量，不加载已训练的 B0/B1/B2/B3 重建 Decoder。原 B1/B2/B3 封存文件不改动。依赖代码复制到本次独立 model_code 后，仅修复 qp_anchor_joint4.py、dynamic_panoptic_controller.py 中的 Child 硬编码。

新文件：sprecon/budget_variant.py、prepare_budget_variant.py、budget_report.py；基础 SpatialInitializer、数值安全头和输出检查支持配置预算，原1024×64默认行为保留。
