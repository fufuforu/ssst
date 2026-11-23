# 训练与评测协议

与完成的 B1_numericfix_v2 同一原数据、预适配冻结 VGGT、ZERO理解权重、SAM缓存、Context/Target采样、8337训练窗、8337补齐至8344的原epoch顺序、seed42模型初始化、原epoch采样种子、256分辨率、SH1、Renderer、原 RGB/辅助损失、AdamW/LR/warmup/scheduler、独立分支norm1裁剪和混合精度。4 Epoch，每Epoch1043步，共4172次优化；8卡×1，global batch8不变。较大 Token 数会增加注意力成本，GS减少不意味着显存必然降低。

训练资源允许3090/4090/A6000，8卡，32CPU，240GB主存，训练时限72h（不是耗时承诺）。实际GPU峰值与吞吐记录在原训练日志；正式训练前同一8卡代码先跑 offsets=[0,1,2,1391,4171] 五步前后向 smoke。通过数值有限、精确4096/32768预算、梯度、冻结和DDP一致性后，重新初始化正式训练，smoke权重不用于正式训练。尚未运行GPU前，不宣称实际显存或真实前后向已通过。

沿用B3已验证的同一只读SAM缓存及完整payload SHA256钉住策略；把SHA manifest独立复制到本次目录，不重建/覆盖公用Mask。保留同设备在线确定性审计与跨设备差异记录。

恢复检查点在第100步、每250步和每Epoch保存rolling模型+Adam+各rank RNG，保留独立最终live模型；均位于本次 /space/mawb 目录。此版本与原B1训练器一样拒绝覆盖已启动目录；若后续需故障恢复，须先记录原因并独立修复恢复逻辑，不把重跑当续训。

依赖链：训练成功→4卡导出同1860窗/312扫描/142房间→1卡官方SIU3R评分→CPU报告。Context2/Novel4、原PNG、GT哈希、Camera协议、颜色空间及官方depth scale+shift不变。导出参数更新必须为0。历史B0/B1/B2/B3正式结果直接复用，不重新评分。报告与原B1比较PSNR/SSIM/LPIPS/AbsRel/RMSE/Context PSNR、逐房间配对bootstrap置信区间与真实图像。

TensorBoard: http://192.168.1.240:6006/#timeseries，run为SPToken_B1_4096x8_fresh4；train/*是训练批次指标，siu3r_epoch4/*仅正式评测成功后在Step4172写入。
