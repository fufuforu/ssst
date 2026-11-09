# D从零4epoch续训至8epoch：4view评测路径修复重提

2026-11-09，用户明确授权修复并提交D评测，后续指标完整汇报SIU3R的11项。

独立目录：`experiments/instok_Dfresh8_eval4_pathfix_20261109_v1`。
原训练与失败评测目录保留：`experiments/qpanchor1_instok_Dfresh4096_continue4_eval4_20261106_v1`。

源权重SHA256 `a03413602f2d9325bd49e5fdd33e51cd5c655e0d5f20ca3ba6be42b70366aa5a`，已完成累计8epoch/8344更新，4096token、4view训练。无需重训，也未提交训练。

故障：77160评分时scorer.BASE是eval/fresh4，却用该BASE查找PROTOCOL_AUDIT.json；实际协议文件在eval目录。新scorer只将该读取改为`Path(__file__).resolve().parent / 'PROTOCOL_AUDIT.json'`。归一化该赋值表达式后的完整AST与原版一致，所有评分数学操作均保留。

独立复制3个已成功生成的冻结冒烟窗口，逐文件SHA相等，非硬链接，避免评分写回影响原始产物。新配置指向独立blocks目录；原始训练配置和已完成权重绑定复制不变。训练代码及官方评分源码继续使用原来已封存、逐文件SHA校验的不可变快照依赖。

CPU核验PASSED：全部运行文件/外部依赖/最终checkpoint SHA；8epoch8344更新绑定；3个保存的逐帧评分恰有8帧，Novel4与原Target6正确覆盖；4分片精确覆盖1860窗口312场景；Python语法及shell检查；全部Slurm test-only通过。独立评测快照SHA `7f2526e35f13e50b28a737fb0f1ebcddf33c6c9c3ea9781da5c505fcd07c24cd`，workspace/blocks双副本。

|阶段|作业号|资源|
|---|---|---|
|复用3窗口重新冒烟评分|80720|1GPU|
|正式四分片|80721_0–3|4个独立1GPU任务|
|合并|80722|CPU|
|正式评分|80723|1GPU、CPU8、128GB|
|汇总及11项CSV|80724|CPU|

全部依赖afterok，失败自动取消下游；允许全部3090/4090节点11/12/13/14/17/18，无A6000请求。一次调度接收核对全部PENDING，尚未验证修复后的GPU评分通过。已停止轮询。

口径：Context4输入，Novel4，Target8=4Context+4Novel；汇报AbsRel、RMSE、PSNR、SSIM、LPIPS、Context mIoU/mAP/PQ、Target mIoU/mAP/PQ，理解项乘100，另保存Novel4与originalTarget6重建指标。formal_11metrics.csv在fresh4子目录输出；继承arm名fresh4仅是loader选择名，此权重是累计8epoch，不得误标为4epoch。

本次新增已完成指标另见`docs/SIU3R_11metrics_report_20261109.csv`，其中均为原2view协议：SIU3R官方实测、1024适配4epoch基线、Anchor-level Membership以及a组配对full-K/FoV。a组本次配对重算值与历史a记录区分，历史结果不覆盖。

后续用户通知检查时，检查80720–80724和完成收据；不得重复提交。

## User resource revision: A6000 only for remaining GPU stages

User confirmed four Context inputs/4096tokens and requested A6000. Initial resource read found80720 scoring-only smoke already RUNNING. It completed while changing partitions. Updating80721 partially succeeded: elements1/2/3 moved toA6000 and started node15/node20, while element0 had already started3090 and could not change partition. Manual requeue was disabled by Slurm. Kept all three A6000 workers; cancelled only80721_0, submitted80731_0 onA6000 afterany:80721_0. Replacement backs up any partial shard0 artifacts before starting, preserving original predictions rather than overwriting. No additional training.

Merge80722 now depends on afterok:80721_1:80721_2:80721_3:80731. Score80723 changed toa6000, summary80724 remains afterok80723. CPU merge/summary resource partition does not request GPUs. Maximum four generation workers remain. At bounded acceptance,80721_1 onnode15,80721_2/3 onnode20 RUNNING A6000;80731_0 pending A6000, old80721_0 COMPLETING after cancellation. Running source/metric code and configs unchanged. Runtime GPU forward for new A6000 workers not yet checked. No further polling.

Detailed resource revision and wrapper SHA: experiments/instok_Dfresh8_eval4_pathfix_20261109_v1/a6000_resource_revision/HANDOFF.json. Future checks must use80731_0 plus80721_1/2/3; do not treat intentional80721_0 cancellation as a new evaluation failure.
