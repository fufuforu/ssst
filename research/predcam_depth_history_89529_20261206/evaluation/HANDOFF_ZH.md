# v3近似S2GS v4评测入口（本轮未提交）

训练目录为streamvggt_2view_explicitid_gsaware_predcam_depth_history_20261206_v3。训练、默认评测共用预测相机和内参的辅助构造函数；Novel只定位，不更新GS/Query/ID/OME。严格校验重复Context一致与scale1。保留GT-Aligned评测入口作为显式对照。

沿用1860窗口、2Context+4Novel、All6主结果、Online/FinalScene及原v4 PSNR/SSIM/mIoU/T-mIoU/T-SR。CPU协议验证已通过。最终模型只在fresh训练成功完成4172步后加载，本目录尚无GPU评测结果。
