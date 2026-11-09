# InstTok后续优先级：先重建，后质量头

用户2026-11-03最新方向：先保证重建接近或超过SIU3R，再训练质量头。该指令不取消/修改已有五组主模型实验，不关闭当前主模型原有理解监督，不授权将旧质量头直接迁移后冒称已验证收益。

已核实：InstTok适配基线74460的configuration.json与RESULTS.json均为quality_head=false，正式重建Target6 PSNR23.9009243，Novel4 PSNR23.6706085。当前未使用额外IoU质量校准头。

历史mIoU/mAP主结果C8_Cal使用冻结Baseline8上的Token+GS质量头。正式完成收据及RESULTS.json来自 `/space/mawb/ssst/group_plus/semantic_resolution_v1/frozen_baseline8_gs_quality_20261025_v4_export_recovery`：Native8 Target mIoU58.3530422、mAP23.6259088、PQ66.7204111；C8_Cal为59.5256689、26.8533856、65.6059871。RGB/深度渲染相同，PSNR均23.6308038，backbone_updates=0。质量头改善排序/像素竞争，未改善重建，PQ存在下降；与当前InstTok的相机/渲染条件不同，不能直接用PSNR差异归因于适配或质量头。

渲染器影响尚无同一GS、相机、K和裁剪条件下的双renderer配对实测，不能估计dB或声称已解释与SIU3R的差距。当前full-K gsplat保留cx/cy；SIU3R固定版本的FoV rasterizer使用对称投影。背景/近远裁剪在当前InstTok协议已为黑色/.1–100m。核对差异时应固定同一GS/相机/K/分辨率/SH和数值单位，先做有限样本配对渲染诊断；不能为刷指标静默改动正式评测协议。

后续顺序：汇总现有五组同协议重建；对齐本地SIU3R相同1860窗口/2输入的参考结果及渲染差异；同时观察官方Target6主指标与Novel4诊断，避免仅输入视角收益掩盖泛化；确定主模型与评测协议后，冻结主模型单独训练适配本模型的Token+GS质量头，并以Native/Rank/Cal消融验证mIoU/mAP/PQ。不能保证旧头收益原样迁移。

本轮仅核对与记录方向，没有提交新训练/渲染诊断或修改现有作业。
