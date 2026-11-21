# 实现与验证

独立分支 `research/structure-aware-token-20261121`；实现位于 `structexp/`，没有编辑原模型源码或历史checkpoint。

- `support.py`：共享局部坐标/有限支持；B1等参数残差；安装到审计过的 `_decode_partial_gaussians_at` hook。
- `experiment.py`：封存前端Context缓存；三组strict reset；真实Stage A与参数恢复；live几何/外观训练；Novel评价；最终权重和状态导出。
- `prepare.py`：固定训练/验证房间，校验数据/资源hash，CPU测试，复制原model_code与新源码，封存配置与source manifest，生成独立sbatch。
- `checkpoint_audit.py`：CPU meta构造后真实strict assign加载源checkpoint；不把它描述成GPU forward测试。
- `report.py`：真实指标聚合、配对差值、bootstrap、训练曲线、RGB/Depth/error图、真实Child中心与GS形状轴。Figure1是方法示意；Figure2选择前3验证窗口的高/中/低各向异性Token，不伪称已定位墙面/椅子腿。

配置：`configs/structure_aware_token_20261121/B0.json`、`B1.json`、`B2.json`。实验目录中的configuration.json保存实际共同预算、随机顺序与数据列表；SOURCE_MANIFEST.json锁定运行源码字节。测试：`tests/test_structured_token.py`。

CPU验证覆盖完整65536中心的初始化等价、各Token独立且Child共享、SO(3)与尺度范围、有限支持无自由旁路、参数量一致、梯度及合成单batch拟合、checkpoint模块往返、bfloat16与真实hook接口、仅中心改变而shape输出逐位保留。真实checkpoint GPU渲染等价、真实RGB拟合与Stage B不应由这些CPU合成测试推定，状态见VALIDATION与作业收据。

禁用结构：`model.child_support.enabled=False`恢复该组当前原始自由offset生成。加载最终模型：先构造/安装原Anchored模型，再根据checkpoint内arm/bound安装支持模块，最后strict加载保存的model state。B0不安装新分支。
