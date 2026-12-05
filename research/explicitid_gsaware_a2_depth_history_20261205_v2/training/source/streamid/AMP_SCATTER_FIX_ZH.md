# 首步 ID 混合精度 Scatter 修复

作业 88458 在 A6000 / 3dimage-15 上运行 3分39秒，FAILED / 1:0。两个固定场景初始因果、Backbone、受控 ID 和 FPS 空间/真实渲染检查均通过；两路预测局部/累积 RGB PSNR 最低 83.14dB，是执行路径接近程度而不是重建质量。原始逐 Token 对比仍失败并保留，不能称严格等价。

首个训练步前向中，MOTIP IDDecoder 在 BF16 autocast 下返回 BF16，unknown Object Features 和预分配 logits 为 FP32。index_copy 要求 source/destination 同 dtype，因此在 identity.py 的写回处报错，未进入 Backward/AdamW。实际更新 0，metrics.jsonl 为0字节，无 Checkpoint、Overfit 或质量指标；不是已确认的显存 OOM，完整训练显存仍未验证。

修复仅在 index_copy 前 result.to(dtype=logits.dtype)，保持公开输出类型并保留 autograd；不改 ID Dictionary、Temporal Mask、Teacher Forcing、Loss、FPS、网络或超参数。官方 MOTIP FP32 logits parity 仍通过。

CPU 与 CUDA autocast 对 index_copy 的策略不同：CPU 会自动提升到较宽类型，所以普通 CPU BF16 正例不足以覆盖 CUDA 错误。新增测试仅在 scatter 处关闭 CPU 的自动提升，用真实 CPU BF16 MOTIP 计算检验 CUDA 的同类型约束；覆盖 FP32/BF16 输入 × checkpoint 开关，检查真实 Decoder 输出 BF16、输出 buffer 类型、NEW/有效对象筛选及 trajectory/decoder 两类有限且非零梯度。共33项CPU测试通过。旧源快照在此严格约束下触发相同错误，负例收据 FPS_AMP_NEGATIVE_CONTROL.json；这不是声称在 CPU 原生 autocast 下复现 CUDA 行为。

新独立尝试 fps_overfit_v2 继续同两场景、4 Context +4 Novel、256次更新、原 A6000 48GB 单卡配置，不恢复不存在的训练状态，不覆盖 v1。仍先通过检查及完整真实首步再继续过拟合，并在训练后复验因果与渲染。GPU 混合精度修复、Backward、参数更新及 Overfit 必须以新作业实测收据为准，不能用 CPU 测试代替。
