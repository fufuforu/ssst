# 新基线与GS-aware更新版：统一代码审阅入口

本分支同时包含[新A2-Causal基线](../streamvggt_a2causal_20261204/README.md)及本目录的GS-aware更新版。两版共同恢复A2理解监督与后处理，并使用因果累积RGB/Mask渲染；更新版进一步接入原89321的完整 **GS有效中心 + 3D RoPE + Gaussian Group Encoder双向Memory Update**。

## 两版对照

| 设置 | 新基线 | GS-aware更新版 |
|---|---|---|
| A2多对一监督、独立sigmoid、正负分类分开、alpha归一化 | 相同 | 相同 |
| SAM超点初始化、Adapter图像特征、anchor源像素membership、16GS共享 | 相同 | 相同 |
| A2 NMS/竞争去重后MOTIP 1:1；训练同GT多个query共享Word | 相同 | 相同 |
| Context因果前缀、Novel最终场景 | 相同 | 相同，早期场景快照不可被后续更新污染 |
| GS-aware双向Memory Update | 关闭 | 开启，完整89321组合 |
| Error head、选择性扩展、Token-specific Gate | 无 | 无 |
| 新增Token | 每帧全部1024×16GS | 每帧全部1024×16GS |
| 初始化和预算 | fresh seed42、4epoch/4172步、8卡 | 相同；280个公共小模型初始张量逐字一致 |
| 正式评测 | Online / Final Scene，各Context2/Novel4/All6 | 相同1860窗口和指标模块 |

两版均重新训练；不加载旧Baseline、89302或89321的训练权重。当前上传是源码与检查快照，不宣称新模型已经改善指标。

## 先读这些文件

| 内容 | 更新版代码 | 新基线对照 |
|---|---|---|
| 实验定义 | [EXPERIMENT.json](training/EXPERIMENT.json)、[详细交接](training/HANDOFF_ZH.md) | [基线定义](../streamvggt_a2causal_20261204/training/EXPERIMENT.json) |
| GS-aware双向注意力、同ID分组及残差门控 | [ome.py](training/source/streamid/ome.py) | 基线无OME |
| GS有效中心、13维Group输入、Encoder、更新后位置刷新 | [gaussian_geometry.py](training/source/streamid/gaussian_geometry.py) | 基线无此模块 |
| S2Tok 3D RoPE原实现 | [rope3d.py](training/source/streamid/vendor/s2tok/rope3d.py) | 无 |
| 推理追加/更新、训练不可变前缀快照 | [model.py](training/source/streamid/model.py) | [基线model.py](../streamvggt_a2causal_20261204/training/source/streamid/model.py) |
| 原GS head重解码接口 | [reconstruction.py](training/source/streamid/reconstruction.py) | [基线重建](../streamvggt_a2causal_20261204/training/source/streamid/reconstruction.py) |
| RGB、Local/Global Mask、梯度隔离及OME梯度检查 | [training.py](training/source/streamid/training.py) | [基线训练step](../streamvggt_a2causal_20261204/training/source/streamid/training.py) |
| 真正训练入口和8rank GPU前置检查 | [train_distilled.py](training/source/streamid/train_distilled.py)、[verify_ome.py](training/source/streamid/verify_ome.py) | [基线入口](../streamvggt_a2causal_20261204/training/source/streamid/train_distilled.py) |
| 两种正式渲染、预测与诊断 | [evaluate.py](evaluation/evaluate.py) | [基线评测](../streamvggt_a2causal_20261204/evaluation/evaluate.py) |
| 两版自动对比 | [compare.py](training/compare.py) | 读取两版正式完成收据 |

[objects.py](training/source/streamid/objects.py)、[losses.py](training/source/streamid/losses.py)、[identity.py](training/source/streamid/identity.py)、[rendering.py](training/source/streamid/rendering.py)与新基线逐字相同；理解特征来源、MOTIP及A2后处理未再修改。目录含继承的历史辅助脚本，实际入口以表格和sbatch为准。

## 接入时需要审查的边界

1. **独立sigmoid通道**：global channel为ID slots+2Stuff，无void特征列；同GS同ID多query取max。OME读取全部通道的最大值，零质量/两Stuff不进入Thing attention；通道不归一化，路由、membership加权detach。
2. **GS几何**：16GS按opacity加权Weiszfeld中位数求有效位置；每次历史更新重新解码后刷新。原Anchor与Radius仍用于GS head，未被有效位置替换。
3. **双向更新**：当前与历史的两方向始终读取更新前Token/Color Token；Q/K融合Group Feature并施加同坐标系/尺度的3D RoPE，V仍传原Spatial/Color特征；保留membership加权和标量残差门控。
4. **Group Encoder**：相对XYZ3、log scale3、归一化协方差6、opacity1，共13维；共享MLP13→128→256和opacity加权pool。GS属性/有效中心detach，Encoder正常通过重建学习。
5. **真正因果渲染**：training_scenes每append一次立即保存解码快照；第一Context用首次场景，第二Context用更新后累积场景，Novel用最终场景。禁止从最终更新记录重解码早期Context。
6. **梯度隔离**：理解mask对GS/view/K detach，不能训练OME/重建/学生；RGB可训练OME与Group Encoder，但不能经离散路由/membership回传OTAM/MOTIP。OME参数归入重建优化与clip组。

[89321_reference](89321_reference/)仅保存旧实验对应的OME/几何/RoPE/解码源码，供核对移植机制；它不是本版本的执行入口，不包含旧训练权重。

## 正确性检查

- [理解分支11项检查](training/CPU_VALIDATION.json)：实际A2 loss/NMS/assembly数值对照、sigmoid/alpha、负query权重、多对一ID梯度、真实Model.step去重和前缀渲染等。
- [GS-aware 35项检查](training/GSAWARE_CPU_VALIDATION.json)：同时更新、有效位置刷新、坐标/尺度与child顺序不变性、透明GS、Group梯度/优化器更新、BF16/FP32边界、独立sigmoid路由、三帧训练与流式回放一致、未来不污染首帧、公共初始化与重建完整前向一致。
- [双模式评测协议检查](evaluation/CPU_PROTOCOL_VALIDATION.json)及[自动比较检查](training/COMPARISON_CPU_VALIDATION.json)。

GPU短测还会执行完整gpu_contract、8卡3步真实训练、学生头RGB梯度与参数变化、理解隔离、OME/Group Encoder学习梯度、checkpoint往返、cache一致性、真实双模式All6前向。正式训练必须依赖短测成功。上传不额外等待GPU进度，运行状态以服务器完成收据为准。

## 训练与评测作业

| 版本 | GPU短测 | 4epoch训练 | 双模式1860评测 |
|---|---:|---:|---:|
| 新基线 | 89339 | 89340 | 89341 |
| GS-aware更新版 | 89351 | 89352 | 89353 |

每项8卡，3090/4090/A6000任意节点。CPU汇总89354依赖两版评测都成功；训练与评测相互依赖，不增加训练组或模块独立消融。正式checkpoint仅保留最新完整提交，短测checkpoint往返验证后清理。

Online：每Context用当时场景/类别投票，Novel最终场景。Final Scene：最终场景渲染全部6视角。分别报告Context2/Novel4/All6的PSNR、SSIM、mIoU、T-mIoU、T-SR及前景void；两模式Novel应一致。继续使用此前选定的近似S2GS协议v4，不宣称作者精确复现。Local mask IoU、匹配query分类准确率、有效query、teacher-forced ID Accuracy(existing/NEW)及实际OME匹配/历史更新Token数均记录。

## 上传范围

包含完整训练/评测源码、配置、启动脚本、CPU检查、说明与提交收据；不含数据集、模型权重、optimizer、缓存、训练图像或凭据。训练/评测source分别对应独立快照，内容一致。绝对路径保留供集群审计，外部运行需要映射数据与资产环境。源实验代码及作业均未因本次上传而修改。
