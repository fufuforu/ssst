# B3 训练与评测协议

从 B2 configuration.json 复制原协议；fresh native seed42 + 原 ZERO understanding 初始化，不加载 B0/B1/B2 训练 Decoder；新增共享模块 seed20261121。冻结同一预适配 VGGT，原 SAM、数据快照、8337训练窗、每Epoch1043更新、共4Epoch/4172更新、global batch8、原视角采样/顺序/分辨率、RGB损失/先验/LPIPS调度、AdamW、LR、mixed precision 和梯度裁剪不变。

独立目录与源代码校验，不覆盖正式Baseline或运行中的B1/B2。8卡3090/4090/A6000任一种可调度资源，非强制A6000。正式训练前使用同一代码在8卡执行 offsets=[0,1,2,1391,4171] 五次真实前后向 smoke，并验证GS预算、有限梯度、图隔离、冻结状态、参数更新、多卡参数一致和支持扰动；smoke权重不用于正式训练。通过后重新初始化训练4172步。保留第100步、每250步和每Epoch的滚动 model+optimizer+各rank RNG 恢复检查点。

评测链：完成训练→4卡导出同1860窗/312场景、Context2/Novel4，原相机对齐、原PNG与GT哈希核对→1卡调用原SIU3R官方Evaluator（8ea80166be76854f938e90521f1a5b688b755c87）→CPU报告。B0直接复用已完成的Epoch4官方结果，不重复算指标。B1/B2若已完成正式评测，则报告自动纳入；未完成不编造结果。逐房间配对PSNR bootstrap 10000次，保留单种子限制。

真实最终checkpoint RGB及Error Map来自正式PNG；局部支持图来自正式导出时、GT渲染前捕获的模型内部状态。TensorBoard训练与正式SIU3R指标使用同一B3 run。
