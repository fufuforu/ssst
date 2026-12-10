# v2 Pipeline 与监督边界

## 完整前向

1. RGB 依次通过原冻结 StreamVGGT、预测相机/深度、SAM/Superpoint 与 Token/Gaussian 重建，保持 89557 step4172 + B0c 初始化。
2. 当前 Superpoint 构造 Observation Queries。P1a/P2a 将历史 Query 与当前 Query 联合解码；P1b/P2b 独立解码当前观测，再单独读取历史 Query。
3. 新增、同构的 `PersistentStateUpdater` 给当前观测提供小残差；冻结分类、Membership、ID heads 对新模块仍可求导。所有原有参数冻结。
4. 解码后的观测经 Explicit ID 对预测持久状态形成 old-word 概率和 NEW gate。只使用真实输出 word 对应的置信度。低有效性观测不参与关联。P2 额外用历史 Gaussian 在预测相机下的 Mask/alpha/depth/RGB/confidence 形成软空间支持；缺少投影不封锁 NEW。
5. 同 ID 多个观测以最高置信度观测为种子；类别一致且当前 Anchor Mask IoU≥0.3 才可在 b 组聚合。不同物体争抢 ID 的不相容观测退回 discovery。a 组每个历史状态只读取一个最强当前观测。
6. updater 更新有当前观测的持久 Query；未观测状态原样保留。最终分类和 Token Membership 由更新后的 Query 经冻结 heads 预测。b 组已融合观测不作为另一实例输出，剩余 discovery 经类别/Mask 去重初始化新状态。
7. 真实光栅化后统一执行 A2 NMS/面积竞争与全局 ID 竞争。历史槽没有绕过竞争的特权；同 ID 重复且重叠的候选被抑制，不相容的不同实例可进入 NEW。最终每个 ID 只提交一次。
8. `GuidedModel.transition` 同时服务训练前缀 `append_predicted` 与正式 `step`，更新 ObjectMemory、PersistentMemory、scene_records 和 OME。GT 不在任何这些 API 的参数内。

## 四种对应关系

| 关系 | 建立位置 | 是否可使用 GT |
|---|---|---|
| 当前 Observation → GT instance | 原 A2 source support purity | 只在 Loss 内使用；保留原支持多对一信息 |
| Persistent state → 跨帧 GT identity | `SupervisionLedger`：已提交新状态第一次有可靠支持标签时绑定，既有绑定不换目标 | 只在 Loss 内使用，不写回生产 Memory |
| Observation → Persistent state | Explicit ID、NEW gate、候选有效性和竞争；P2 加软投影 | 禁止 GT 参与前向。Loss 另用 ledger 定义实际预测历史词表下的 ID 目标 |
| Persistent state → Spatial Token/Gaussian Membership | 更新后的 Query 与当前 Anchor 特征预测 sigmoid，按 children 继承给 Gaussian | 渲染 Mask 对 GT 的 BCE/Dice 监督；GT 不用于生成 Membership 或选择历史投影 |

## 监督对象与恢复

历史状态绑定的 GT 当前可见时，监督目标保持同一个 GT。多个预测状态绑定同一 GT 时，只有一个持久读出正样本，其他可见候选做重复竞争；不可见或未绑定历史忽略分类/Mask 监督，不因缺 Mask 直接删除。当前 discovery 只在有效历史读出覆盖该 GT 时承担重复候选负监督；覆盖需要当前观测、类别正确且 Mask IoU≥0.5。仅“该 GT 曾出现”不构成覆盖。历史丢失或读出失败时，当前支持候选可以重新获得该 GT 的监督。

P1a 的物体层使用唯一身份目标。P1b 在此基础上保留独立 Observation 分支的原 A2 多对一 CE/BCE/Dice 与 ID 监督，再与物体层取均值，不把每个观测当作一个独立持久身份。实际生产 Observation → state 的 ID NLL 使用冻结 Explicit ID 的可微输出与 Loss-only ledger 目标；未知及被污染状态仍保留在竞争词表中。没有添加新的对比、深度或存在性 Loss。

正样本按 GT 分组求均值，Stuff 仍按原固定两槽监督，duplicate/no-object 的相对权重保持 0.1。全局和 Novel Mask 损失沿用原目标与预测相机，只使用监督侧的 teacher-forced channels，不写回正式状态。新版本不是原论文标签算法的逐行复现。

## 实际方案差异

| 方案 | 解码/聚合 | 监督 | 三维历史信息 |
|---|---|---|---|
| P0 | 原逐帧 Query + 后置 Explicit ID | 原 A2 多对一与原 Loss | 原 OME，不接入新持久查询模块 |
| P1a | 历史/发现联合解码，每状态单个可靠观测更新 | 身份固定、物体层唯一目标、可恢复发现 | 无历史投影引导 |
| P1b | 观测独立，可靠同物体观测融合，再持久读出 | 观测 A2 多对一 + 唯一物体层，均值权重 | 无历史投影引导 |
| P2a | 与 P1a 相同 | 与 P1a 相同 | 软投影支持历史读取、关联排序及 updater 输入 |
| P2b | 与 P1b 相同 | 与 P1b 相同 | 相同软先验用于观测融合与状态读取 |

四组 updater 参数 schema、数量、初始权重种子、优化器和 500 更新预算一致。a/b 的解码计算与监督组织不同，不能把 a/b 差异归因于三维信息；三维结论只能在 P2a/P1a、P2b/P1b 内比较。P2 控制包含同 checkpoint 关闭先验及对应打乱；单个历史状态时打乱无效果，会在状态数诊断中体现。

## 冻结诊断和检查点

当前不解冻任何原权重。门禁分别验证 classification、BCE、Dice、ID 到新增模块的有限非零梯度；如某项缺失，必须先修复或给出诊断，不通过增加训练步数绕过。frozen hash 覆盖全部原参数（包含 teacher）。checkpoint 保存 updater、optimizer 与 Python/NumPy/CPU/CUDA RNG，恢复到新 updater 后比较实际自由推理输出。训练可用 `--resume` 精确继续，不自动从头重训。

训练仍为 2 context + 2 novel。历史预测状态在前缀处 detached，沿用原快速验证的截断训练边界；没有宣称长序列 BPTT。各组训练期均加入 10% 历史 decoder 输入丢弃及 2% 相对特征噪声，投影/关联仍基于预测历史；正式 eval 无扰动。

## 评测与限制

继续固定 96 个训练窗口、48 个目的性验证窗口和 12 个物理场景独立 holdout。此次用户明确要求 holdout，因此所有完成方案均评测固定 12 窗，不再沿用旧 U/R 清单中只对正结果触发 holdout 的条件。StageA 仍只用于机制诊断。固定前三个场景各评测 4/8/16 帧前缀；帧严格递增但数据本身稀疏、有间隔，不能称为连续原始帧遮挡基准。长序列只评测，不扩大训练。

原 mIoU/T-mIoU/T-SR/PSNR/SSIM/LPIPS 定义保留。新增 posthoc 诊断包括 raw Query 重复、最终重复提交、同 GT 多状态、ID 切换/保持、错误关联、NEW、可见性间隔后恢复、未观察状态不变性和渲染 Membership IoU。Mask AP 使用类别感知、分数排序的实例匹配及 IoU0.50:0.95 的 101 点插值；此新增指标单独定义，不冒称 COCO 官方工具或替换旧指标。没有真实不可见 GT 标注时，不凭状态数推断模型知道物体存在。

P3 保留旧版本研究记录，但新加载入口拒绝 P3，不训练、不扩展、不修改历史 Membership。
