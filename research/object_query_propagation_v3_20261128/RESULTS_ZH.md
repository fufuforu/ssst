# V3实现与真实GPU验证结果

最终版本位于 `/space/mawb/object_query_propagation_v3_20261128`。设计、论文和官方代码依据见 `DESIGN_ZH.md`，完整源码快照为 `source_snapshot_v3.tar.gz`，文件校验为 `SOURCE_SHA256SUMS`。

## 实现

历史Object Query与当前SAM/预测几何Proposal拼接，统一3层Object Decoder进行Self-Attention及当前图像/三维场景Cross-Attention。历史实例ID原位继承，预测visibility门控残差；出视锥历史不更新但永久保留。Proposal的learned objectness与novel-birth独立决定加入100槽Memory，未使用对象Affinity、推理Hungarian、对象GRU Fusion或TTL退出。原Semantic Token GRU保持。

训练criterion使用独立GT身份账本：已绑定历史不重匹配，Proposal只与未被有效历史绑定表征的GT匹配；只有实际接纳的已分配Proposal建立长期绑定。未接纳者继续得到发现/理解监督，先前未建立Memory的目标可重新发现。GT从不进入前向State或接纳门。Candidate/Historical GS直接关联同一套Memory，Admission按共有槽位在对应历史物体内判断冗余；Object接纳与Spatial Token接纳分开。

重建、颜色Decoder、Spatial初始化、数据读取及streaming_v1支撑源码均与父B2相同；保留1024×16、100槽、四帧完整BPTT及原manifest。最终再次检查父B2源码哈希未改。没有提交正式训练。

## 验证证据

- 26项CPU测试通过，包含完整四帧生产监督函数反向、BF16 Birth、历史不可见保留、GT隔离、拒绝后重发现、拒绝Proposal梯度、实例固定绑定、Admission等价、状态恢复及指标汇总。
- GPU作业88265在3dimage-16的1张RTX A6000上COMPLETED，`preflight/COMPLETE.json`为PASSED。程序约199.5秒，峰值约26.70 GiB。
- 两个真实训练窗口来自scene0000_00、scene0000_01。全宽四帧前反向及两次完整AdamW更新通过；第二次包含已建立的AdamW moments，并覆盖成熟阶段非零LPIPS及完整理解loss开销。
- 第一窗口自然Birth为0，但所有四帧拒绝Proposal梯度均非零，Object Decoder实际更新；不因无Birth判定方案失败。
- 第二窗口自然Birth为2→2→23→23个活动对象，保留先前身份；末帧分类目标到首帧Proposal Query的梯度非零。所有拒绝Proposal仍有有效学习路径。另以真实Proposal/当前帧特征建立显式历史fixture，验证四帧Query及visibility梯度、出视锥逐位保留。自然前向和fixture分开报告。
- 无GT/无推理Hungarian的实际四帧推理和State保存恢复通过。重建、深度、semantic mIoU、instance AP、panoptic PQ/SQ/RQ和新增对象指标的真实验证与TensorBoard事件检查通过。
- 比例指标范围检查通过；槽位身份继承正确计数23/23。此项只证明ID路由稳定，不代表模型语义身份预测正确。

## 修复记录

88263发现Birth分数BF16写入FP32 Memory的类型错误，已显式统一状态写入dtype并补autocast测试。88264的前后向/推理已通过，但收尾发现空历史帧虚增身份正确计数、均值/最大值按总和汇总；已修复并增加GPU数值范围检查。上述问题及旧源码/收据在attempts/88263、attempts/88264保留。最终有效结果为88265，旧TensorBoard事件已移出活跃目录。

## TensorBoard与边界

服务： http://192.168.1.240:6009/#scalars ，run为 `preflight_88265`，事件目录为 `tensorboard/preflight_88265`。父B2的6008服务未改。

本次证明工程闭环、监督和梯度路径可运行，不证明重建或理解性能提升；两次更新和一个验证窗口不足以评价质量。新对象发现、重复Birth、语义身份一致性等原始数值保留在SAMPLE与METRICS_SMOKE收据中，没有质量准入阈值。尚未验证八卡同步或正式训练收敛。正式训练需后续明确启动；本次无自动提交链。
