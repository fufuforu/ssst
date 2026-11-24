# A2 后续正式评测
baseline256_fresh4
重建4096×16=65536GS；理解宽度256，读取semantic256；累计4epoch，新增训练0epoch。
|配置|Novel PSNR|SSIM|LPIPS|对齐AbsRel|对齐RMSE|
|---|---:|---:|---:|---:|---:|
|A2原fresh4|24.445665|0.782070|0.286088|0.057288|0.170138|
|baseline256_fresh4|24.445649|0.782070|0.286088|0.057288|0.170138|
理解：{"context_miou": 0.591309767961502, "target_miou": 0.5886303767561912, "context_pq": 0.6868370292136436, "target_pq": 0.6768937926737363, "context_map": 0.26827457547187805, "target_map": 0.26372718811035156}
上述context_*对应Context2；target_*来自单独导出的Novel4，不含Context。官方分割与图像/深度评测启用。
重建房间CI见PAIRED_CONFIDENCE_INTERVALS.json。新宽度与anchor读取同时变化，单种子，不能当作单一维度因果消融。
保留VGGT/SAM冻结、Context-only理解监督与梯度隔离，L_U不反传重建。主模型epoch数不包含冻结几何预适配。
