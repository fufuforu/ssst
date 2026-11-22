# B1 第119步非有限梯度：证据与数值修复

## 已知故障事实

86816的8个rank均成功执行118次更新，第119次在重建分支梯度检查处退出。所有rank的前向loss、RGB指标、visibility、Chamfer和opacity项仍为有限数；此时LPIPS权重为0。不是已记录的OOM，也不是仅FP32范数平方溢出：原脚本已经使用FP64范数，实际梯度元素出现NaN。

`GRADIENT_FAILURE_119_rank00.json`中，`non_rgb_activation_head.deconv.weight`形状640×2048，仅6144个元素NaN；bias形状640，仅3个元素NaN。外观Decoder及SH/Opacity输出头不在坏参数清单中。其余几何Decoder/初始化大量NaN可能是上游反传及DDP all-reduce扩散，不能据此认定8个房间都坏了。日志没有记录首个坏算子的栈或原始raw tensor，不能仅凭这一份日志宣称已直接观测到119步的具体中间值。

## 定位到的确定性缺陷

封存`native_scannet/anchor_geometry.py:_decode_partial_gaussians_at`为：

1. `raw = head.deconv(tokens)`；
2. `native_value = head(tokens)`；
3. 最终中心使用`a + r * raw_xyz`，只拼接`native_value[...,3:]`。

但是第2步原`PartialClipActivationHead.forward`仍计算`sign(raw_xyz)*expm1(abs(raw_xyz))`。这一份绝对位置完全没有用于最终中心，仍在autograd图里。raw坐标约超过89时，FP32/BF16 expm1可能溢出；被丢弃的XYZ收到零上游梯度，却在`Expm1Backward`形成`0 × Inf = NaN`。最终实际位置和loss可以保持有限。

这会产生一个child的3行XYZ参数NaN；对于宽2048的Linear，恰好是3×2048=6144个weight元素和3个bias元素，与失败记录吻合。以上是确定性、可复现的代码缺陷及故障指纹，实际119步是否由它首先触发仍需相同训练轨迹的GPU回放确认，已设置强制确认门槛。

## 实际完成的验证

- FP32和BF16最小反传复现：无用绝对位置出现3个Inf，实际输出有限，3个raw XYZ梯度NaN；Scale/Rotation梯度有限。
- 使用实际2048→640 Linear及64个child，复现6144个weight/3个bias NaN，与日志数量相同。
- 修复前后有效前向输出逐值相同；正常范围内梯度一致。
- raw XYZ=1000时，修复后仍按原`a+r*raw`生成，未引入tanh或offset clipping。
- 6项数值与训练协议回归测试通过，见`LOGS/NUMERIC_HEAD_TESTS.log`。
- 真正启动2进程CPU DDP，复现NaN all-reduce；清空旧梯度、修复并重算同一批次后，前向一致、反传有限，只执行1次有效optimizer step。见`LOGS/NUMERIC_DDP_RETRY_TEST.log`。

## 修复内容

`sprecon/numeric_head.py`直接从同一raw张量计算原Scale的exp/clamp及原Quaternion normalize，再拼接原局部中心。去掉无用的绝对位置计算和重复Linear调用；不增加参数，不修改中心公式、半径、Scale/Rotation激活、外观头、Renderer、Loss、学习率、采样或训练预算。不是用nan_to_num掩盖坏梯度，也不跳过出错样本。

B2当前进程及其源码、参数、优化器和评测依赖均未修改。该修复针对B1的无效计算图；正常有限情况下与原实现数学等价，不把B1改成B2。

## 隔离回放与续训策略

新目录：`experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v1/`。原失败目录和日志保留。由于原脚本仅在Epoch边界存checkpoint，旧118步没有可恢复权重，需要从同一scratch初始化回放；不加载B0 Decoder。

新脚本检查共同初始化权重hash与失败实验一致，逐rank检查前119步源样本索引一致。原逻辑先运行；只有捕获真实有梯度前向中的弃用XYZ溢出，且反传实际失败，才允许修复：

1. 保存实际溢出parent raw tensor及索引/半径，并对它重现CPU反传缺陷；
2. 所有rank核验该缺陷证据；若无证据或是其他NaN，立即失败，不套用修复；
3. 清空坏梯度，恢复当前批次前的Python/NumPy/CPU/CUDA RNG；
4. 移除弃用激活，重算同一批次，检查前向指标一致性和全部梯度有限后，才执行本步唯一一次optimizer更新；
5. 继续原4172次有效更新、4Epoch。若256步内没有重现该机制，停止回放而不冒充根因已确认；修复后再次非有限也会失败。

新增滚动checkpoint在100、119、每250步及Epoch边界保存，含优化器、准确progress和各rank RNG。保存频率不改变训练样本、更新步数或优化器配方。实际GPU确认将写`train/NUMERIC_REPAIR_CONFIRMED.json`；未生成前，不宣称真实119步根因或GPU修复已验证。

TensorBoard沿原B1入口写新曲线并通过purge_step=0清除旧失败曲线的显示；旧事件已复制存档。修复B1的SIU3R导出、评分和总汇总将重接依赖，B2链保持原状。
