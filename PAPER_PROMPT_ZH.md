请基于 https://github.com/fufuforu/ssst 的 paper/instok-experiments-20261109 分支与我讨论近期InstTok实验。首先读取 RECENT_EXPERIMENTS_ZH.md、CODEX_HANDOFF_20261109_ZH.md、paper_records/instok_20261109/SOURCE_INDEX.json，再沿索引读取对应variant的source_overrides与未变化的根源码。不要默认读main，也不要把旧11月4日状态当作实时状态。

请先输出：1）适配基线、a/b4096续训、D基线微调与D从零续训的版本/初始化/视角/预算对照；2）六项受控消融各改哪些代码、保留哪些监督，是否包含参数化变化；3）生成RGB+K与GT渲染监督的边界、实际梯度流；4）1024/4096是重建token而非物体query，SH阶数与FoV/full-K的区别；5）质量头的GT-free输入、IoU标签、dev选模与固定Cal；6）2view Target6、4view Target8和Novel4的统计口径。每项给真实文件路径/函数依据；无法访问时列出缺失文件，不能声称已读。

完整汇报SIU3R11项：AbsRel、RMSE、PSNR、SSIM、LPIPS、Context mIoU/mAP/PQ、Target mIoU/mAP/PQ；另注明Novel4结果。只填写有RESULTS和完成收据支持的数字，新的未完成项写TBD。w/o Gradient Isolation尚无当前六项同配方的新正式实验，不能搬用历史候选。不要把SH4配置25系数说成当前CUDA实际计算25系数，也不要把质量头写成提高PSNR或文本指代的语言头。先陈述源码事实和证据限制，再提出可验证的分析与后续实验建议。
