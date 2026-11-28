# A6000训练/推理视角容量测试

独立容量实验，不改动baselinecoverage的88217等训练任务。使用冻结预训练Omega/SAM、fresh任务模块，当前1024Token/帧、16GS/Token、RGB256、已知K、12层Decoder+6层颜色、分块理解Loss和checkpoint。没有训练完成权重，必须将结果解释为当前初始化/预测Admission下的结构容量，不代表训练后实际最大场景。

使用两个真实ScanNet场景scene0000_00和scene0000_01，每场景校验511个按时间分布的RGB/depth/panoptic/pose文件，足够256Context+255中间Target。推理只将当前帧送GPU，历史RGB不重编码；CPU保存真实输入文件不会成为持久场景状态。

训练视角数逐档1/2/4/8/16/32，首次OOM后对上下界进行整数二分细测；每个长度全新进程、模型和AdamW，在单张A6000上连续2次完整优化更新，第二次包含已建立的AdamW moment。完整BPTT、全部历史Context和有效Novel前缀、Solo及理解/生命周期监督保留。按照成熟阶段update2000/4060测量LPIPS非零和理解warmup已完成的开销，同时保持辅助匹配分支开启（bootstrap_total20000仅为容量探针，保守覆盖该额外分支）。它不是实际收敛训练，无权重产物。逐项记录forward/backward是否通过和optimizer是否通过，OOM记录具体阶段。

推理逐档1/2/4/8/16/32/64/128/256，使用torch.no_grad与bf16，允许语义lift的rasterizer adjoint在局部enable_grad；保留场景状态、每帧渲染当前视角，释放该帧完整输出和上次临时GS，记录实际累计Token/GS、分配/峰值显存和耗时。预测Admission，没有强制全接纳、Token上限或历史淘汰。首次OOM后在区间细测。不同长度fresh进程，同场景前缀一致。

边界：最大可通过视角数不只由帧数决定，还依赖新区域、Admission、对象数量和模型权重；不能把短序列容量简单外推到任意视频。到32训练/256推理仍通过时记录bounded_by_test_ceiling=true，结论为“至少支持”，不是硬件极限。OOM后只在已测两条序列上给出经验边界，不能保证所有数据通用。单卡完整AdamW不同于原八卡ZeRO优化器分片，单卡容量可能更低，不宣称测到了八卡训练上限。

每次子测试最长90分钟，作业时限48小时；实现/数据异常会终止并保留receipt，不当作显存边界。训练/推理测试独立CUDA进程，异常不会污染下一长度的allocator。输出results/<mode>_sceneX_viewsN.json，最终SUMMARY.json；无自动训练/模型发布或额外任务。

3项CPU测试通过：四帧与生产scopes一致；1/2/8/16/32前缀不使用未来Context/Target；no_grad允许局部adjoint梯度。源代码hash和bash/Python语法检查后提交单卡A6000，不固定节点。提交后只核对一次调度接收，不轮询或等待GPU结果。

原88220训练部分已完成：两个场景均11帧通过两次完整优化更新，12帧未通过；随后推理因inference_mode与局部adjoint不兼容失败，不是推理OOM。88225仅续测推理，保留训练结果；本次检查首场景1/2/4/8帧推理PASSED，尚未确认最终容量。提交时收据中的GPU_execution_verified=false是历史快照。
