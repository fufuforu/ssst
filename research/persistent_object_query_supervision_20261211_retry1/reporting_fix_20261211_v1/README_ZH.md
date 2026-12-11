# 评测报告序列化修复与完成情况

## 已通过的 GPU 门禁

90661在3dimage-12单张RTX3090运行41分54秒后COMPLETED。P1a/P1b/P2a/P2b四份收据全部GATE_PASSED：三次有效更新、classification/BCE/Dice/ID分项梯度、全部原参数冻结哈希、新updater/optimizer恢复、两帧RGB推理、同入口重复控制、训练前缀/step逐位比较全部通过。重复控制Query与scene channels误差均为0。具体数值见COMPLETION_REVIEW.json和父目录gates/。

## 尚未完成的工作

P0评测90662运行17分47秒后FAILED。已执行完48窗计算，但在最终json.dumps写报告时失败，内存中的结果没有成功保存，不能报告为已完成评测。后续五个任务90663–90667从未启动，四组正式短训更新数仍为0。旧失败日志、原始报告源码和成功门禁全部保留。

失败直接来自persistent_evaluate.py记录predicted_state时保留了CPU Tensor形式的ids和kept字段，Python JSON默认不接受Tensor。

## 修复范围

1. persistent_evaluate_fixed.py由GPU验证过的原报告源码生成，只把诊断ids/kept改为tolist，并将最终写出换为严格数值转换与原子写出。
2. report_json.py显式支持Tensor、NumPy数组/标量，保留NaN/Infinity报错，不用字符串或None掩盖未支持的对象。序列化成功前不触碰目标文件。
3. run_stage.py先验证父目录原CODE_SNAPSHOT、五份成功门禁收据和本补丁封存，再显式载入修复版报告模块。基线调用原启动器；训练在同一进程运行原persistent_train.py，使报告模块版本保持明确。
4. 没有改写任何GPU验证过的原文件。原模型、Loss、训练、指标计算、窗口、权重、checkpoint、RNG设置及500步预算逐字节保留。修复是输出层变更，因此复用90661成功门禁，不重新做三步训练。
5. PATCH.json列出精确文本替换，启动前重新计算并验证生成关系，禁止补丁超出声明范围。OVERLAY_SNAPSHOT.json固定新启动器与报告代码。

## 测试与调度

新增测试覆盖含Tensor/NumPy的嵌套报告、非有限值不覆盖旧报告、未知对象拒绝，以及真实evaluate收集/指标聚合/写出/缓存读取的CPU结构集成，涵盖P0与四个方案。这些测试只验证工程输出，不作为模型效果证据。

新任务只恢复P0与下游短训/汇总。90661已真实通过，基线可直接调度，执行前仍核验门禁收据。旧五个无法满足依赖、从未启动的任务会取消，成功门禁和失败P0不改写。任务仍单GPU，允许3090/4090/a6000任一节点；短训自动执行step0/100/300/500、48窗、12 holdout与小量4/8/16帧评测；P2含关闭/打乱对照。提交后一次接收核对，停止轮询。

正式结果继续写在父实验目录evaluation/和run/，使用同一套已验证模型代码。报告输出使用本目录修复模块，来源与hash由本目录收据记录。

## 本次接收状态

P0/90676已在3dimage-12单GPU RUNNING；P1a/90677、P1b/90678、P2a/90679、P2b/90680与CPU汇总90681均为PENDING/Dependency。90661成功门禁未重跑。已停止轮询，等用户通知后查结果。
