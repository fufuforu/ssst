# 内部验证与正式横向评测

内部训练：8337窗口、2Context+2Novel监督、4epoch/4172更新/globalbatch8；训练无中途验证，结束执行1625独立clip均值验证。该结果只作内部诊断。

正式评测：相同SIU3R val_pair.json的1860窗口，2Context输入+原4Novel，全部6Target评分；以此前公开SIU3R/StreamVGG88791采用的user_selected_all6_approx_S2GS_protocol_v4为准，并非作者精确复现。

- RGB主值是clamp[0,1]后的float/fixed1 PSNR与torchmetrics SSIM，逐图平均，主表All6，另报Context2/Novel4。
- mIoU是Thing18类、逐帧union非空类别均值，再对有定义帧平均，GT void区域前景计FP。
- T-mIoU每个GT对象独立选类别兼容的最佳固定预测ID；T-SR独立选类别无关的最佳固定预测ID，GT可见的每帧预测mask非空即成功；不暗加IoU成功阈值。允许不同GT复用一个预测ID，两个指标不是共同的Hungarian一一匹配。
- 所有GT Thing对象（含单帧可见对象）计入，未匹配0，按对象出现次数加权，不平均clip分数。All6 GT分母须7417。使用所有预测Thing全局ID1..256，Stuff/void实例0。
- Context用预测camera/K；Novel的GT camera只经Context baseline RMS比例和首帧坐标系转换，不用目标RGB/深度优化。图像生成只收到Context RGB。
- 历史raw-uint8 PNG辅助指标越界会回绕，已标为无效辅助项，不能替换主值。

[基线正式评测入口](baseline/formal_eval_1860/evaluate_streamvgg.py)、[更新版正式评测入口](ome_update/formal_eval_1860/evaluate_streamvgg.py)、[指标源码](baseline/formal_eval_1860/selected_metrics.py)。正式评测使用最终4172步模型和学生头，不加载optimizer，不新训练，不新增模型checkpoint。

源中保留服务器数据路径和校验逻辑，但未上传场景清单、图像、标签或相机文件。CPU验证可以证明数据适配/指标合同、同环境RGB参考一致和模拟严格加载逻辑；实际最终权重加载/GPU首步需要作业运行后验收。
