# 当前研究结构：A2 原生重建与两级场景表征

以 commit `125128889ee4c61d4d2d45c32e5e61f64d3c613b` 的88398源码为基础，新建 [TwoLevel A2](object_query_twolevel_a2_20261129/README_ZH.md)。原 [88398版本](object_query_a2_screen_20261129/README_ZH.md) 独立保留用于消融。严格单帧VGGT+场景定位实验在本地保留搁置，没有提交训练。

当前方案：上一帧/当前帧 RGB+已知K输入冻结适配VGGT；第一帧重复自身。采用原A2预测位姿/深度，不新增Camera Head。A2原生2048维重建、12层几何Decoder、6层颜色Decoder、RGB Patch+Plücker颜色支路和训练权重保留。历史Spatial Token与新1024 Queries联合解码，全场景GS每步重新生成，关闭Spatial Admission，四帧4096 Tokens/65536 GS。

持久场景表征只包含Spatial Token与Object Query。A2名称为SemanticMemory的二维特征提取器无时间状态；本版删除流式SemanticState/GRU及历史逐GS语义缓存。

| 版本 | 对象初始化及跨帧更新 | Object Cross-Attention K/V | 对象关联 |
|---|---|---|---|
| B2 | A2超点初始化；Affinity+Hungarian+Object GRU+Birth | 当前二维语义特征 | 当前贡献门控融合二维证据与A2逐GS局部特征；独立sigmoid |
| V3 | 同B2初始化；历史+候选联合Self-Attention；可见性门控+Birth+TALA | 当前二维语义特征 | 与B2完全相同 |
| V4 | 100 Learned Queries固定槽位传播 | 新旧Spatial Token投影与三维位置编码 | Token级Softmax，16个子GS共享概率 |

B2/V3对不可见GS使用重建Token+Child Descriptor局部特征；不保存历史语义。V4理解路径不读取二维语义、SAM候选或超点候选，也不做语义lifting；原生重建仍可使用SAM/超点。理解到重建的detach边界保留，GT只用于监督。

阅读顺序：

1. [Pipeline及已知差异](object_query_twolevel_a2_20261129/README_ZH.md)
2. [实际统一逐帧计算图](object_query_twolevel_a2_20261129/screen/model.py)
3. [A2超点初始化/逐GS特征](object_query_twolevel_a2_20261129/screen/a2_understanding.py)
4. [原生重建及因果双帧前端](object_query_twolevel_a2_20261129/screen/native.py)
5. [B2](object_query_twolevel_a2_20261129/variants/b2/b2/objects.py)、[V3](object_query_twolevel_a2_20261129/variants/v3/b2/objects.py)、[V4](object_query_twolevel_a2_20261129/variants/v4/b2/objects.py)
6. [在线推理](object_query_twolevel_a2_20261129/screen/online.py)、[联合Preflight](object_query_twolevel_a2_20261129/screen/joint.py)
7. [实验协议](object_query_twolevel_a2_20261129/protocol.json)、[CPU验证](object_query_twolevel_a2_20261129/verification/CPU_VALIDATION.json)

原A2依赖源码继续保留在 [shared_stage_a2_runtime_20261128](shared_stage_a2_runtime_20261128)。未上传权重、数据或特征缓存。当前短筛选沿用64训练/24验证场景、seed42/43、每臂128步及原筛选规则，候选只执行2步八卡联合Preflight，不自动提交正式长训。GPU状态见实验收据；CPU通过不等于GPU已通过。
