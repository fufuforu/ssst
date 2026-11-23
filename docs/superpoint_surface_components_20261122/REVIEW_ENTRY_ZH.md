# B3 源码审阅入口（2026-11-23）

B3 是独立的「局部表面分量分解 + 64 个 Child 显式归属」实验。它不是平面/曲面/细长结构的语义分类模型；这是用户要求先尝试的第一步。B1/B2 保留各自独立封存实现。

## 从这些文件开始

1. [`sprecon/surface_components.py`](../../sprecon/surface_components.py)：同超点 K=16 支持点的距离连通分量、精确 Child 配额、严格 mask 的支持权重、覆盖种子偏置与间距控制的有界残差。
2. [`sprecon/model.py`](../../sprecon/model.py)：同 B1/B2 的超点预算、FPS、特征初始化，B3 的 SurfaceCenters 安装位置及 native geometry/appearance 接口。
3. [`tests/test_surface_components.py`](../../tests/test_surface_components.py)：两层分离、预算、空/退化支持、梯度、扰动、非塌缩及分量归属检查。
4. [`sprecon/sam_cache_parity.py`](../../sprecon/sam_cache_parity.py) 和 [`tests/test_sprecon_sam_cache_parity.py`](../../tests/test_sprecon_sam_cache_parity.py)：只读 SAM 缓存校验、缓存/在线排列和硬件边界差异审计，不修改共有掩码。
5. [`sprecon/prepare_surface.py`](../../sprecon/prepare_surface.py)、[`sprecon/prepare_surface_repair.py`](../../sprecon/prepare_surface_repair.py)：初始准备器与实际 v2 修复准备器。
6. [`runtime_snapshots/sprecon/train.py`](runtime_snapshots/sprecon/train.py)、[`configs/B3_actual_v2.json`](configs/B3_actual_v2.json)、[`runtime_snapshots/train.sh`](runtime_snapshots/train.sh)：实际作业 86944 的封存训练脚本、配置和启动器，不只是代码生成模板。
7. [`runtime_snapshots/siu3r_protocol/export_original.py`](runtime_snapshots/siu3r_protocol/export_original.py)、[`runtime_snapshots/score.sbatch`](runtime_snapshots/score.sbatch)：正式图像导出及原 SIU3R 评分入口。

完整方法见 [METHOD_ZH.md](METHOD_ZH.md)，协议见 [TRAINING_PROTOCOL.md](TRAINING_PROTOCOL.md)。[CODE_REVIEW_MANIFEST.json](CODE_REVIEW_MANIFEST.json) 记录文件来源和 SHA256；[SOURCE_SHA256SUMS](runtime_snapshots/SOURCE_SHA256SUMS) 为原运行清单，清单中的缓存哈希文件本身未上传。配置保留真实集群绝对路径以便溯源，在其他环境运行前需要映射路径及准备依赖，不会自动下载训练资产。

## B2 到 B3 的实质差别

B2 在 Anchor 的整个局部支持集中预测权重。B3 先做几何距离连通分解，每个非空分量至少分配一个 Child，其余预算按 sqrt(分量有效点数) 确定性分配；每个 Child 的权重严格限制在所属分量内。残差幅度由该分量的局部尺度、输入可靠性与最近跨分量间距控制。没有新增可学习参数、结构分类头、GT 几何监督或损失。1024 Token、每 Token 64 GS、SH1 和其余解码参数保持不变。

这不能保证任意曲面内插正确，也不能识别近距离粘连表面；详见方法中的局限。不把有界残差或距离图说成已经理解了几何语义类别。

## 已核实的运行状态

2026-11-23 的检查确认：B3 作业 86944 已完成 4 Epoch / 4172 次正式重建优化，冻结模块更新为 0，优化器末态有限。训练完成收据在 [receipts/](receipts/)。B3 的正式评测尚在导出阶段，暂不宣称重建质量改善。

B1/B2 已完成同一 SIU3R 正式评测：Novel PSNR 分别为 24.036376 和 22.995988，历史 B0 为 23.670609。B1 初始化有 RGB 收益，当前 B2 生成机制没有额外收益；这些分数不代表 B3。

## 审阅验证与边界

本次核心 CPU 单元测试 20 项通过；416 个已发布 baseline Python 依赖与 B3 封存 model_code 逐文件 Git blob 哈希一致。主要 B3 模型文件也与实际训练 source 字节一致。未上传 checkpoint、优化器、图像/深度或 SAM 掩码，未修改训练运行目录及无关工作区改动。
