## 最新检查：GPU门禁已通过，恢复报告写出后的任务链

90661四组GPU门禁全部通过：三步/分项梯度/冻结hash/恢复/RGB/精确一致性均通过。P0/90662在48窗最终报告写出时因Tensor不能JSON序列化失败，四组短训尚未开始。仅增加reporting_fix_20261211_v1输出层修复，原GPU验证源码与门禁均保留；不重复门禁。

新增CPU输出测试4项通过，含P0和四组真实报告收集/聚合/保存/缓存读取结构集成。恢复链：P0/90676 → P1a/90677与P1b/90678 → 配对P2a/90679与P2b/90680 → CPU汇总90681。唯一接收核对：90676在3dimage-12单GPU RUNNING，其他等待依赖；该RUNNING不代表P0已评测成功。旧90663–90667五个未启动任务已取消。已停止轮询。详见reporting_fix_20261211_v1/README_ZH.md、COMPLETION_REVIEW.json与SUBMITTED.json。

以下为历史记录，以本节和LATEST_STATUS.json为最新状态。

本次唯一提交接收核对：新门禁 **90661** 在 **3dimage-12** 单GPU RUNNING；P0 **90662**、P1a **90663**、P1b **90664**、P2a **90665**、P2b **90666**、CPU汇总 **90667** 均为PENDING/Dependency。RUNNING不代表GPU门禁通过。旧90591–90596六个未启动依赖任务已取消，父失败现场保留。已停止轮询，等用户通知完成后再查。

# 2026-12-11 独立确定性重试

当前目录：`/space/mawb/persistent_object_query_supervision_20261211_retry1`。新分支：`research/persistent-object-query-supervision-20261211-retry1`。

父门禁90562失败，短训未开始。[本次检查与修复报告](reports/RETRY_DETERMINISM_ZH.md)说明已确认的阶段证据和剩余GPU不确定性。仅补齐原基线确定性设置、增强重复推理控制和失败收据；原逐位断言、模型、Loss及预算保留。新作业信息以本目录SUBMITTED.json、SHORT_TRAIN_SUBMITTED.json为准。

下文为父版本研究说明和历史提交记录，其中旧目录、分支及905xx作业号只作为来源，不能代替本次重试状态。

# Persistent Object Query：身份监督与状态更新 v2

独立研究目录：`/space/mawb/persistent_object_query_supervision_20261210_v2`。独立 GitHub 分支：`research/persistent-object-query-supervision-20261210-v2`。父版本源码、权重和实验结果均未覆盖；父提交为 `2d5bf8cfb083829d2948ad28c38e5ba65fd45cbf`。

本轮目标是先建立可靠视频分割式持久 Query 基线，再检验三维历史先验的额外作用。Persistent Query 本身不作为创新主张，P3 暂停。

## 审阅顺序

1. [原始源码问题与修复](reports/SOURCE_AUDIT_ZH.md)。
2. [GenVIS / MOTR / TrackFormer / DVIS / DVIS++ 机制对照](reports/VIDEO_METHODS_ZH.md) 与 [固定来源](REFERENCES.json)。
3. [完整 Pipeline、四种对应关系与监督边界](reports/PIPELINE_SUPERVISION_ZH.md)。
4. [当前工程验证](reports/PREFLIGHT.json)、[运行/交接状态](SERVER_CODEX_HANDOFF_ZH.md)。

## 实现入口

- [P0 与新解码路径分发](source/streamid/objects.py)，[原 P0 解码器](source/streamid/objects_p0.py)。
- [P1a/P1b/P2a/P2b 解码与观测聚合](source/streamid/persistent_decoder.py)。
- [预测状态、Explicit ID 竞争与软投影](source/streamid/persistent_state.py)。
- [Loss-only GT 身份 ledger 与监督竞争](source/streamid/persistent_supervision.py)，[原 Loss 接入](source/streamid/losses.py)。
- [训练/推理共用的预测状态提交](ugo_model.py)。
- [原训练目标](train.py)、[三步门禁](persistent_gpu_gate.py)、[单卡短训](persistent_train.py)、[可恢复 checkpoint](persistent_checkpoint.py)。
- [固定窗口评测](persistent_evaluate.py)、[4/8/16 帧序列评测](persistent_sequence_evaluate.py)、[重复/冲突/ID/Mask AP 诊断](persistent_diagnostics.py)。
- [针对性 CPU 测试](tests/test_persistent_state.py)、[训练/窗口协议](PLAN.json)、[稀疏因果序列计划](SEQUENCE_PLAN.json)。

P1a 联合历史与发现查询并做唯一物体监督。P1b 保留观测层 A2 多对一监督，将可靠同物体观测融合后由唯一持久读出预测。P2a/P2b 分别只给对应 P1 增加软三维先验；四组新增网络参数量和更新预算相同。关闭先验的配对 P2/P1 已有数值一致性测试。

## 验证顺序和结果边界

CPU 测试不是 GPU 门禁。真实门禁需完成每组 3 次更新，分别核验分类/BCE/Dice/ID 梯度、全部原参数冻结哈希、新 updater/optimizer 恢复、两帧 RGB 推理和训练/推理状态提交一致性。作业接收或 RUNNING 不代表以上通过。

只有门禁通过后才运行 100/300/500 步短训；P2 短训还要求配对 P1 完成。脚本先生成 P0 固定基线，再训练。每个完成方案评测既定 48 窗和 12 窗，P2 另做关闭与打乱。没有新增八卡训练入口；未启动任何 P3 训练。具体已运行状态以交接文档和收据为准。

```bash
python3 runtime.py -- -m unittest discover -s tests -p 'test_persistent_state.py' -v
# 门禁提交与完成核验遵守 /space/mawb/AGENTS.md。
# 以下短训命令只在核实门禁通过后使用：
python3 runtime.py -- persistent_train.py --branch "$PWD" --variant P1a
python3 runtime.py -- persistent_train.py --branch "$PWD" --variant P1b
# P2a/P2b 等配对 P1 结果核查后再决定提交。
```

完整短训、holdout 与长序列结果尚不能由 CPU 检查推导。失败与负结果必须保留，先修复明确工程问题，不增加模型容量、训练预算或改变窗口掩盖问题。

## 网页端 GPT 建议检查项

请区分生产预测和 Loss-only GT ledger，检查身份绑定是否可能被错误关联改写；历史、当前观察与唯一持久物体层是否混用；不可见状态是否无变化；重复竞争是否既防止同 ID 多次提交，又允许丢失状态后重新发现；P1b 是否只聚合相容观测；P2 是否真正只用过去帧与预测相机。还应审查 actual-history ID Loss 的目标、冻结 heads 到 updater 的梯度、checkpoint 恢复、全局 Mask 监督与推理的差异，以及新增指标的分母与空预测行为。

## 发布与依赖

发布源码、协议、测试、研究对照与完成收据；权重、数据、环境、缓存、训练日志、逐窗大结果和下载的外部论文/源码留在服务器。使用原有只读权重与冻结 runtime，因此仓库不是可直接下载即运行的独立环境。原始 v1 交接和历史 CPU 记录保存在 `reference/legacy_v1/`，仅为来源记录，不能作为 v2 验证证据。

## 自动短训依赖作业（用户追加授权）

门禁90562成功后，先运行共享P0评测90591，再并行运行P1a/90592与P1b/90593；P2a/90594、P2b/90595分别等待配对P1成功，最终CPU汇总90596。各组仍为500步，原模型代码与门禁封存文件保持不变。启动前还需通过四组真实门禁收据核验。此安排取代上文人工决定提交P2的时序；当前唯一接收核对均为等待依赖，尚无短训结果。详见 [依赖提交记录](SHORT_TRAIN_SUBMITTED.json) 和 [启动器](run_short_stage.py)。
