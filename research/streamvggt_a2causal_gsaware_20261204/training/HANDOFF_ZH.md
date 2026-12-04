# 新基线 + 89321 Gaussian-aware OME：理解分支恢复后的更新版

本实验与当前A2-Causal新基线配对重训，不使用旧89321/89302权重。基线已有短测89339、正式训练89340、双模式1860评测89341，保留、不重提。更新版独立fresh seed42、8337训练/1625内部验证、2Context+2Novel、4epoch/4172步、8卡3090/4090/A6000、每帧1024×16；数据、LR、重建监督及新理解机制与新基线一致。

## 本次接入

从旧实验源码/指标归档中读取89321实现，独立参考目录 /space/mawb/a2causal_gsaware_reference_20261204 ，只包含源码，不含训练权重。

- 16个GS中心以opacity加权Weiszfeld几何中位数作为有效位置，当前/历史均使用；历史Token更新并重新解码后同步刷新中心/属性。原始Anchor、Radius继续作为GS head的原始解码输入，不改写。
- 复用原89321的S2Tok 3D RoPE：统一因果场景坐标与尺度，对双向Q/K旋转；256维中每轴42对、尾部4维不旋转，rho4.5。无加法位置MLP。
- Gaussian Group Encoder使用相对XYZ、log scale、归一化协方差6项和opacity，共13维，13→128→256共享MLP、opacity加权pool。GS输入/中心detach，Encoder可训练；融合token和group特征形成Q/K，V仍分别传Spatial/Color特征。
- 同Thing全局Object ID分组，membership加权、全局残差门控；双向均读更新前记录，更新后重新解码。无error head、选择性扩展或Token-specific Gate；全部Token追加一次。

## 与新理解分支兼容

新基线objects、losses、identity、rendering、diagnostics、evaluation等文件逐字保留，继续A2多对一、独立sigmoid、正负分类分开、alpha归一化、A2 NMS/竞争过滤后才MOTIP1:1。每SpatialToken的16GS仍共享membership，特征来源不变。

OME路由适配slots+2Stuff、无void的独立通道，读取全部通道的最大值；零质量和两Stuff通道均不进入Thing attention。一个GS同ID的多个query仍max聚合，无重复概率相加；OME路由和membership门控detach，RGB不会经其反传到OTAM/MOTIP。Mask渲染detach GS、view、K，包括OME更新后的GS；理解损失不训练OME/重建/学生头，RGB训练OME和Group Encoder。

## 因果场景快照

training_scenes在每次append后立即decode并保存该时刻前缀场景。第一Context使用首次快照；第二Context使用更新后的GS1+GS2；Novel用最终场景。不能从最终更新后的records重新decode第一帧，否则会泄漏未来更新。更新采用函数式记录，不原地污染旧快照。

Local Mask Loss仍读当前帧更新前GS与query，和基线保持一致；额外因果Global Mask Loss从第二帧起，第一帧不重复；Novel global mask继续使用最终场景。推理同样先本帧A2去重/MOTIP关联，再OME更新与累积渲染。Online保存当时预测；Final Scene使用最终GS和最终类别投票。

## 正确性与门控

- CPU_VALIDATION.json：新理解分支11项行为测试，包括真实Model.step的NMS去重、MOTIP与累积前缀。
- GSAWARE_CPU_VALIDATION.json：原89321 GS-aware完整行为/梯度/坐标尺度/透明GS/元数据刷新测试；新增独立sigmoid路由、三帧training_scenes与流式逐步回放一致、未来帧变化不影响首帧快照、RGB到OME但不到membership；280个公共小模型初始张量与新基线bit-identical；原重建完整forward与decode helper重构前数值一致；所有基线配置字段相同。
- 新评测目录CPU_PROTOCOL_VALIDATION.json：实际双模式render_sample，Online前缀RGB与类别投票快照、Final Scene All6、Novel输出一致。
- GPU短测先执行原89321完整gpu_contract，随后8卡3步实际训练，检查RGB到学生头/OME/Group Encoder梯度、理解隔离、membership梯度、initializer梯度、参数变化、8rank checkpoint往返、cache一致性、内部8窗口与真实All6双模式8窗口前向。通过后正式训练才允许启动。

原重建仅加入89321原有decode_tokens接口，head公式不变；OME参数归入重建优化/clip组。短测checkpoint完成往返后删除，正式训练每次安全提交完整新checkpoint后只留最新。

## 正式评测和比较

独立评测 /space/mawb/streamvggt_2view_a2causal_gsaware_siu3r1860_eval_20261204_v1 。同一1860窗口与近似S2GS协议v4，Online/Final Scene各自Context2/Novel4/All6五指标与前景void比例；局部IoU、匹配分类、有效query、teacher-forced ID(existing/NEW)诊断一致。额外记录自由推理匹配/更新的OME Token数，避免把未发生关联误当更新机制无效。

compare.py在新基线89341和更新版正式评测都成功后，CPU汇总两种渲染×三种范围的PSNR/SSIM/mIoU/T-mIoU/T-SR/void差值和诊断计数，生成COMPARISON.json及COMPARISON_ZH.md。不增加训练组或模块消融。

## 运行与接手

提交后只做一次有界调度核对，不等待GPU首步/完成。RUNNING只代表调度状态，GPU正确性以preflight/COMPLETE.json和8rank检查收据为准。SUBMISSION.json保存作业依赖与状态；用户通知后再检查，不重复提交既有基线或旧已取消任务。

## 作业已提交

更新版短测89351 → afterok训练89352 → afterok评测89353；CPU比较89354依赖afterok:89341:89353。新基线仍为89339/89340/89341。一次有界调度核对如下：

```
89340|RUNNING|3dimage-13|gres/gpu:8|3dimage-13
89354|PENDING||N/A|(Dependency)
89353|PENDING||gres/gpu:8|(Dependency)
89352|PENDING||gres/gpu:8|(Dependency)
89351|PENDING||gres/gpu:8|(Resources)
89341|PENDING||gres/gpu:8|(Dependency)
```

调度状态不代表GPU前向已验证。已停止轮询，用户通知完成后再检查。
