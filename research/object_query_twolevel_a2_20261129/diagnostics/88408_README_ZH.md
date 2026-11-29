# 整段/逐帧推理差异定位：只读诊断

88407通过了A2原生同输入首帧解码检查，但第一次整段/逐帧比较在第一帧GS上不一致（最大绝对差0.015625，6.1%元素超出原容差），尚未执行联合优化器更新。

本目录保持所有原模型和screen/joint.py不变，不修改原有rtol=1e-4、atol=1e-5门禁。新增诊断入口只读取相同B2 seed42 checkpoint与失败的train000窗口，不调用optimizer、不进行训练、不添加持久模型记忆。

单卡依次测量：
1. 超点初始化重复调用，包括sp_query、中心/半径/视觉字段。
2. 原生encoder重复调用；固定latent和seed的decoder重复调用；原A2同输入首帧对照。
3. BF16整段重复、逐帧重复、整段与逐帧交叉比较（四帧GS各属性、membership、类别、离散IDs和active_mask）。
4. 仅在诊断context中复用缓存的原生SP seed，隔离重建初始化输入变化；context结束立即恢复原forward。
5. FP32且TF32关闭时的整段/逐帧对照。

同时记录RNG是否消耗、状态步数/Token数量/唯一IDs、TF32原设置、显存峰值等。最终COMPLETE表示诊断采集完成，不表示联合Preflight通过。REPORT的状态为CAPTURED_NOT_PREFLIGHT_CERTIFIED。诊断结果要用于定位根因，不将BF16误差直接判为通过，也不据此跳过旧门禁。

六组短训结果保存在前序独立目录；本次只分配1张3090/4090，零优化器更新，无正式长训。
