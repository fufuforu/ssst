# 下一版正式评测入口

配套训练目录：`/space/mawb/streamvggt_2view_explicitid_gsaware_sam_depth_history_20261205_v1`。未提交作业、无本版权重与指标。

指标/1860样本/All6主范围/Online和FinalScene沿用近似S2GS v4；相机默认切换到89459测试过的现有学生预测相机+AnySplat式对齐，独立辅助前向使用Context先、Novel后RGB，仅保留相机/K。Context原相机保留，Novel不更新任务场景。没有加载AnySplat权重，不是S2GS精确复现，不能与旧GT相机条件混称完全同协议。

详见配套训练HANDOFF、CONFIG.json、PROTOCOL_INPUTS.json与`source/streamid/evaluation_cameras.py`。数据只读引用已有完整SIU3R快照并固定pair-list SHA。模型源码与配套训练目录逐文件相同。未来作业使用4090；当前未提交。
