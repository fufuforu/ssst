# A2-Causal GS-aware OME 双模式1860评测

父实验 /space/mawb/streamvggt_2view_a2causal_gsaware_20261204_v1 ，完整说明见父实验HANDOFF_ZH.md。

与A2-Causal基线使用相同1860窗口、指标模块、RGB环境、相机策略和Online/Final Scene协议。加载本实验最终4172步权重，严格验证全部非teacher参数及GS-aware配置，不读取旧89321权重。Online的早期Context读取当时OME场景快照；Final Scene使用最终更新后GS；两种模式的Novel应相同。GPU短测会调用本目录真实render_sample作为提交正式训练的前置检查。
