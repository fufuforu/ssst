> 更新：B3 实现及实际运行源码已补充，见 [B3 审阅入口](../superpoint_surface_components_20261122/REVIEW_ENTRY_ZH.md)。下文运行状态为原发布时记录；2026-11-23 已确认 B1/B2 完成正式评测、B3 完成训练。

# B1/B2 源码审阅入口

这是 **Superpoint-guided Spatial Tokens for Feed-forward 3D Gaussian Reconstruction** 的源码审阅快照。请以本分支以下文件为准，不要把仓库中旧的 `structure_aware_token` 各向异性盒原型当成本次B1/B2。

## 当前研究定义

|模型|Token初始化|Child Gaussian中心|
|---|---|---|
|B0|历史正式Global FPS基线|原始自由 `a+r*raw_xyz`|
|B1|超点预算分配、区内FPS、复用几何感知池化|原始自由 `a+r*raw_xyz`|
|B2|与B1相同|同区局部支持点softmax凸组合＋有限幅度残差|

两组均1024 tokens、每token64 GS，总65536 GS，SH1；重建分支从头4Epoch/4172有效updates。冻结同一已完成3Epoch预适配的VGGT，不能把它描述成仅冻结官方原始VGGT。B1/B2训练都不载入B0已训练Decoder。

## 建议阅读顺序

1. [`sprecon/model.py`](../../sprecon/model.py)：`SpatialInitializer`、`LocalCenters`、`install`；B1/B2的唯一核心生成区别在中心路径。
2. [`sprecon/allocation.py`](../../sprecon/allocation.py)：sqrt(P)整数预算、容量重分配、去重、区内FPS和归属/支持索引。正常SAM配置最多512区，>1024是分配器独立边界测试，不是已观测的场景分布。
3. [`tokengs/models/unified_superpoints.py`](../../tokengs/models/unified_superpoints.py)：实际复用的SAM分区、predicted-point lift、局部邻域编码及geometry-aware pooling。不是中心点特征替代池化。
4. [`native_scannet/anchor_geometry.py`](../../native_scannet/anchor_geometry.py)：B0的候选、radius、visual及原始Child头调用。
5. [`third_party/native_querysplat/scripts/models/activations.py`](../../third_party/native_querysplat/scripts/models/activations.py)：原始完整激活头，理解数值故障时必须读它。
6. [`runtime_snapshots/train_original_B1_B2.py`](runtime_snapshots/train_original_B1_B2.py)：B2实际使用、早期B1使用的生成后训练器；由arm配置区分，不是同一个模型联合训练。
7. [`runtime_snapshots/train_B1_numericfix_v2.py`](runtime_snapshots/train_B1_numericfix_v2.py)：最新B1回放/修复训练器的精确封存版本。
8. [`sprecon/numeric_head.py`](../../sprecon/numeric_head.py)、[`sprecon/numeric_guard.py`](../../sprecon/numeric_guard.py)：移除弃用XYZ expm1图、实际故障证据门控、恢复RNG后重算同一批次；Scale/Rotation和自由offset不变。
9. [`sprecon/siu3r_protocol.py`](../../sprecon/siu3r_protocol.py)、[`sprecon/prepare_siu3r.py`](../../sprecon/prepare_siu3r.py)：正式评测复用历史B0 SIU3R分数，B1/B2用相同原PNG导出及未修改官方Evaluator。

最初的`sprecon/prepare.py`是早期串行准备器；实际两组已独立调度，以`runtime_snapshots/B2_original.sh`和`B1_numericfix_v2.sh`及各自SIU启动器为准。

`configs/`保留三组真实配置（包含集群绝对路径作为溯源）；`runtime_snapshots/`保留实际执行的训练器和启动器；`CODE_REVIEW_MANIFEST.json`逐文件记录SHA256与本地来源。根目录的baseline依赖来自本轮封存运行源码，不是别的工作树尚未提交的修改。

## 当前验证边界

这次发布只整理和上传源码，不查询训练调度器、不改动运行中的实验。最近一次检查记录：B2到611/4172步；B1最初在119步失败，第一次数值修复任务又因封存identity相对路径失败；最新修复任务86846已改绝对路径并增加GPU加载前预检。**这些是上次检查的记录，不代表发布时的实时状态。**

弃用绝对位置 `expm1(abs(raw_xyz))` 可导致 `0*Inf` 反传NaN，CPU复现了与旧日志相同的6144个weight/3个bias NaN；数值测试和真正2进程CPU DDP同批次重试通过。真实119步是否由该算子首先触发，仍需GPU回放中的 `NUMERIC_REPAIR_CONFIRMED.json`，当前审阅快照不把该项标为已完成。

没有已完成的B1/B2 Epoch4 SIU3R最终结论。`B0_OFFICIAL_REFERENCE.json`仅是历史基线正式结果，不是新方法分数。`train/psnr_novel`是训练批次目标视图，不是独立验证指标。正式最终评测点使用 `siu3r_epoch4/*`。

## 适合另一对话检查的问题

- H1和H2是否被严格区分？B1是否保留自由offset？两组共同初始化及预算是否一致？
- token分配、去重、source-to-point映射、同区支持与稀疏区后备是否可靠？
- geometry-aware特征是否真正参与初始化并收梯度？是否存在来自理解分支或GT几何的重建梯度泄漏？
- B2的支持权重和有限残差是否形成实际结构作用，是否可能大比例后备或child坍缩？
- 数值修复是否保留实际前向函数、原Scale/Rotation与Loss？门控重试、DDP、RNG和checkpoint是否正确？
- SIU3R协议、历史B0复用、逐房间配对统计和TensorBoard标签是否一致？

请以具体文件/函数/行号给出证据，区分确定代码问题、待GPU验证项和研究假设；不要用新增Loss、扩大预算或续训B0 Decoder来绕过原问题。

## CPU核心检查

在满足项目PyTorch/NumPy/einops/pytest依赖的环境中，以下测试不需要ScanNet或模型权重：

```bash
OMP_NUM_THREADS=2 python -m pytest -q \
  tests/test_sprecon.py \
  tests/test_sprecon_numeric_head.py \
  tests/test_sprecon_tensorboard.py
```

其他训练/协议测试包含原集群封存路径引用，可结合`runtime_snapshots/`和`configs/`审阅；完整训练仍需原数据、预训练权重、SAM及pinned CUDA renderer。源码快照不包含checkpoint、RGB/depth数据、TensorBoard event文件或编译CUDA二进制。

发布前已从独立审阅目录实际运行上述CPU核心检查：25 passed。见`evidence/REVIEW_SNAPSHOT_CPU_TESTS.log`。这不等于GPU回放或完整4Epoch训练通过。
