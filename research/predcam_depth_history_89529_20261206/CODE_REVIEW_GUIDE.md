# 给网页端GPT的代码讨论入口

请以本目录HANDOFF_ZH.md及实际源码为准，区分当前运行路径、兼容旧入口和历史报告。

1. 从config.py、train_distilled.py确认实际构造、资产和固定阈值。
2. 阅读training.py、evaluation_cameras.py、sequential_front.py，解释辅助相机与Context训练图的先后、缓存/RNG恢复、no_grad边界、full BPTT和训练/推理差异。
3. 阅读model.py、a2_superpoints.py、objects.py，追踪动态Query、membership、去重、身份分配和OME顺序。
4. 阅读explicit_identity.py、explicit_runtime.py、losses.py，区分GT历史监督与自由预测历史，分析冲突转NEW及固定阈值局限。
5. 逐项列出RGB5对、Depth3对、global Context Mask2对及各分支梯度边界；参考RECIPE_COMPARISON_ZH.md说明官方复用与必要适配。
6. 阅读evaluation/evaluate.py与selected_metrics.py，解释All6、Online/FinalScene、AnySplat-style/GT-Aligned及T-SR的局限。

请用具体函数和张量说明，不将旧MOTIP文件的存在视为实际使用Hungarian，不把历史结果或短测结果当作89529正式成绩。请明确提出由源码支持的事实及需要实验才能验证的假设。
