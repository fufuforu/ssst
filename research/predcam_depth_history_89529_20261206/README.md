# 89529：统一预测相机的 ExplicitID + GS-aware

当前训练版本代码快照。请先读 [交接文档](HANDOFF_ZH.md) 与 [代码阅读指南](CODE_REVIEW_GUIDE.md)，或将 [核心代码合集](CORE_CODE_BUNDLE.md) 发给网页端GPT。

本版保留A2动态SAM/XYZRGB/Stuff Query、ExplicitID固定NEW门控、GS-aware OME、深度一致性和历史回渲，统一训练与默认评测的预测相机/K。训练2Context+2Novel，4epoch4172更新；正式近似S2GS v4主表All6（2Context+4Novel）。这是因果StreamVGGT上的AnySplat-style适配。

| 代码入口 | 作用 |
|---|---|
| [config.py](training/source/streamid/config.py) | 固定设置、NEW阈值、Loss权重 |
| [train_distilled.py](training/source/streamid/train_distilled.py) | 实际8卡训练驱动、初始化、门禁、保存 |
| [training.py](training/source/streamid/training.py) | 5RGB/3Depth/历史Mask及梯度隔离 |
| [evaluation_cameras.py](training/source/streamid/evaluation_cameras.py) | 训练评测共享相机、缓存/RNG恢复与scale1 |
| [sequential_front.py](training/source/streamid/sequential_front.py) | 逐帧完整BPTT Context前端 |
| [model.py](training/source/streamid/model.py) | Query、ExplicitID、OME与场景因果顺序 |
| [a2_superpoints.py](training/source/streamid/a2_superpoints.py) / [objects.py](training/source/streamid/objects.py) | A2超点初始化与对象解码 |
| [explicit_identity.py](training/source/streamid/explicit_identity.py) / [explicit_runtime.py](training/source/streamid/explicit_runtime.py) | GT监督身份与预测历史关联 |
| [ome.py](training/source/streamid/ome.py) / [gaussian_geometry.py](training/source/streamid/gaussian_geometry.py) | GS-aware更新与几何 |
| [losses.py](training/source/streamid/losses.py) / [rendering.py](training/source/streamid/rendering.py) | many-to-one、sigmoid与渲染 |
| [evaluate.py](evaluation/evaluate.py) / [selected_metrics.py](evaluation/selected_metrics.py) | 正式1860 All6双模式评测 |
| [preflight_then_train.sbatch](training/preflight_then_train.sbatch) | 89529实际启动脚本 |

当前状态见 [发布时快照](status/STATUS_AT_PUBLICATION.json)。SUBMISSION、继承README及旧诊断文件保留原样用于审计，其历史状态不替代当前交接。代码保留服务器绝对路径，不是无需资产安装即可运行的独立发行包；运行需映射现有数据/teacher/SAM/LPIPS、环境、CUDA renderer与依赖。没有上传权重、数据、optimizer，也没有改变正在运行的训练。
