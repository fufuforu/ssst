# RIA 中文交接：训练评测完成，2026-12-08审核

实验根 `/space/mawb/ria_20261207_retry1`。89604训练、89605评测、89606汇总均COMPLETED/ExitCode0；2026-12-07 23:29生成最终结果。没有在本次检查中重训或重评。

阅读顺序：PROTOCOL_ZH.md、REFERENCES_ZH.md → validation/RESULT_REVIEW.json → evaluation/run/REVIEWED_RESULTS_ZH.md → SUMMARY.json/RESULTS_ZH.md。原89599失败现场仍在v1；缺少确定性设置的问题已在retry1修复，所有GPU门禁和三步训练检查通过。

四组从同一89557 step4172初始化，身份模块继续训练4172更新/4epoch/8337窗口/全局batch8。B0原权重保留，B0c为同预算语义对照。其他模型参数冻结；8rank最终头hash一致。五组各1860窗口，2Context+4Novel，Online/Final与固定状态/自身闭环诊断齐全。B0五项主指标与89567完全相同。

结论：本次B1相对B0c没有可靠身份收益；B2相对B1仅+5个正确Existing，尚无稳定提升证据；B3相对B2正确Existing少124个，NEW Precision下降10.585个百分点，主要表现为过多判新。B0c继续训练是本次主要正面来源，不能归因于重建。详细分母、冲突/碎片化/误合并、几何可用率和性能边界见审核分析。

原自动SUMMARY按312 scan ID bootstrap；补充RESULT_REVIEW按物理scene前缀重算区间。B1几何字段是零占位，不应当几何不可用率。显存峰值各组相同、所有头共驻留，deployment减参数只是估算。固定/闭环计数相同符合两Context因果结构，不能声称检验长期OME反馈。单seed、不扩大结论，不基于正式集调阈值。

全部原始JSONL、checkpoint/optimizer/RNG、1860 trace、18600预测文件、逐窗报告和失败现场保留；禁止为了省事重复训练或覆盖结果。GitHub同分支research/ria-20261207，目录research/ria_20261207_v1。当前检查同步聚合结果、审核程序、验证与中文交接；不上传模型、数据、optimizer、环境和逐窗预测。发布提交以PUBLISH.json或Git历史为准。

后续等待用户讨论下一步，本轮不自动追加训练、搜索或长序列实验。
