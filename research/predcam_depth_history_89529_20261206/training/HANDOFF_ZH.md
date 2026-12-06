# 统一预测相机训练：v3

用户授权清理89467实验文件，并统一训练/推理相机机制重新训练。旧checkpoint/优化器及预览、评测NPZ已删除，释放约18.4GiB；旧源码、配置、训练曲线、指标记录及结果保留，归档/清理清单见/space/mawb/retired_89467_20261206_v1。

本版fresh seed42，原官方冻结StreamVGGT teacher＋独立可训练camera/depth头，从头初始化任务模块与optimizer，不从89467恢复。A2真实SAM+未覆盖XYZRGB+Stuff Query、ExplicitID固定NEW=0.18864953517913818、GS-aware OME、1024 Token×16GS/帧、原RGB/SSIM/LPIPS/Depth/历史Mask权重、8337训练/1625内部验证、4epoch4172更新均保持。

训练与默认评测统一预测Context/Novel pose及K：辅助backbone按Context-first/Novel-after独立no_grad遍历，仅取相机；GT相机和K不参与训练step，Novel不能进入GS/Query/ID/OME。先完成辅助定位再建立Context训练图，完整保存恢复cache、模式及RNG。辅助相机仍不反传，学生头继续由原Context回渲及蒸馏训练。Context前端采用已验证逐帧完整BPTT实现，以匹配评测缓存顺序。未启用失败容量试验的LPIPS改动。

CPU验证完成后提交preflight_then_train.sbatch，8×4090。8-rank新相机门禁及原3步完整GPU preflight（LPIPS启用阶段、梯度隔离、历史回渲、OME、cache/因果、checkpoint恢复）全部通过，才由同一作业新进程开始正式训练；未通过则停止。提交后只做一次状态核对，不等待GPU结果。

TensorBoard rank0直接输出tensorboard/run，沿用6124界面并新增v3名称。正式训练后仍有1625内部验证。近似S2GS v4的1860窗口入口准备在配套siu3r1860_v3目录，本轮不额外提交正式评测；默认相机与训练相同，GT-Aligned对照入口仍保留。

89526预检第0步漏传已加载的LPIPS，尚无正式训练更新。已归档failed_attempts/89526，修复传参并通过配置LPIPS=0.05的实际CPU相机预检回归。重提使用preflight_retry1门禁，正式run保持空目录；配方、权重及初始化规则不变。
