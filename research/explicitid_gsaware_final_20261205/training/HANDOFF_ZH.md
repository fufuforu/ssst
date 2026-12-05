# ExplicitID + GS-aware 最终基线

用户授权合并新基线与GS-aware并fresh训练，优先4090；清理三组旧实验的大型产物。后续用户明确要求阈值在训练前固定，不做训练后校准。

本组固定NEW阈值0.18864953517913818，训练、内部验证和正式评测一致。该值来自先前ExplicitID训练内校准的诊断结果；不是新模型训练后选择，也未在1860正式评测上调参。硬阈值仅作用于分配及诊断，不进入反向传播；损失保持NLL+existing关联+0.5 balanced NEW BCE，再乘lambda_id0.1。门控仍须学习区分新旧对象，不能因阈值已固定就认定训练效果良好。

结构：固定原始StreamVGGT教师、可训练相机/深度头与蒸馏；A2多对一匹配、sigmoid membership、逐帧去重；可训练显式投影/历史ID原型和独立NEW门控；旧ID冲突最高分保留，失败者NEW、不取第二候选、不回收ID；GS-aware几何中位数、3D RoPE、GaussianGroupEncoder和因果OME历史更新。身份路由来自预测，GT只用于训练监督和预测后诊断。理解梯度与重建/几何/OME隔离，RGB训练OME。

Fresh seed42，8337训练窗口，2Context+2Novel，8卡4090，4epoch4172更新，原AdamW/LR预算。不读取任何旧训练任务权重。保留原模块构造顺序和fork_rng，非ID初始化保持；GPU短测实际检查ID projection/gate更新、OME/group梯度、相机深度更新、梯度隔离及同步、8rank模型/优化器/RNG往返、缓存和正式双模式render路径。短测通过才启动训练。

只记录训练loss，不每250步验证；250步是完整checkpoint保存，安全提交后只保留最新。训练结束1625内部验证、随后独立1860正式评测。近似S2GS v4 All6（2Context+4Novel）为主，附Context2/Novel4及Online/FinalScene。没有训练后校准作业。

CPU检查已通过：A2/渲染/梯度隔离；真实Model.step的显式历史延续与OME匹配更新；显式ID梯度、因果、置换和优化器往返；GS-aware几何/RoPE/更新及前缀快照；正式双模式渲染。GPU通过与否以preflight收据为准，PENDING/RUNNING不等于已验证。

旧三组保留最终model.pt、源码、TensorBoard、日志、逐窗口记录、汇总和审计；已删除优化器/RNG断点与重复NPZ预测，约40.38GB。旧CHECKPOINT标为inference_only/resumable=false，不可恢复旧训练；原收据保留CHECKPOINT_BEFORE_CLEANUP.json。共享runtime、教师和数据均保留。

TensorBoard同一6124服务保留旧三组，加A2Causal_Final_ExplicitID_GSaware；新组在首个正式训练事件后可见，不伪造loss。所有写入在/space/mawb真实树内。提交后仅一次调度接收核对，停止轮询，用户通知后核查。

作业：短测 89451 → 训练 89452 → 正式评测 89453，均8卡4090。

一次调度快照：
```
89453|A2GSaware_dual1860|PENDING||gres/gpu:8|(Dependency)
89452|FinalExplicitGS_train|PENDING||gres/gpu:8|(Dependency)
89451|FinalExplicitGS_preflight|PENDING||gres/gpu:8|(None)
```

## 89451初始化失败后的资产修复

89451在step0初始化LPIPS VGG16时因独立Torch缓存缺资产触发下载失败，无GPU训练更新。FAILED收据归档preflight_failed_89451。已硬链接本地SHA固定的VGG16，禁止网络的CPU LPIPS前向/梯度检查通过；新增启动前资产SHA校验。模型源码、损失、阈值与预算不变。旧待依赖89452/89453已取消，替换为短测89454→训练89455→评测89456，仍8卡4090。仅一次接收核对后停止轮询。
