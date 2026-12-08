> 最终状态：105文件迁移、窗口/资产/环境/8卡CUDA/Renderer/CPU/LPIPS检查通过，但三次真实流水线均收到外部SIGTERM且用户管理器被停止；Linger=yes也未解决，普通会话退出不是充分解释，现有可读日志不能确认触发者。105没有持续运行任务、正式训练0更新。Linger已恢复原no，失败日志保留failed_launch1/2/3。当前唯一有效执行回退240作业90092（A6000/3090/4090单节点8卡，接收PENDING）。旧90046取消。绝不重复启动105旧服务或恢复旧PID。105迁移副本保留供排查，详见migration/EXECUTION_FAILURE.json和ROLLBACK_TO_240.json。以下旧启动描述仅为历史记录。

> 最新有效启动（覆盖下文旧服务描述）：用户会话管理器两次在SSH会话结束后shutdown并向实验发SIGTERM，均未进入正式训练。普通Popen及前台systemd-run --wait均不够，不能继续依赖旧PID/旧wait连接。已为当前mawb账号启用标准Linger（原值no，无sudo），新唯一服务ugo-m105-20261208-r2.service独立于SSH；一次接收active/running、Linger=yes，完整U GPU门禁/正式训练尚未核实。流水线退出时自动disable-linger恢复原设置，收据migration/LINGER_RESTORE.json；若整机或服务异常终止，后续检查时处理恢复，勿随意关闭其他任务的设置。旧服务/首启日志分别归档failed_launch1、failed_launch2。源90046已取消。已停止轮询。

# U系列105迁移交接（2026-12-08 11:16，北京时间）

当前唯一执行目标：mawb@192.168.1.105（hostname3dimage-5），根`/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1`，8×RTX3090。240原90046在确认hold/PENDING、训练0更新后已取消，不再release或重复提交。其他作业包括Retokenization90041未修改。

## 已验证

迁移253231个文件，原清单24,802,351,343字节；缺失、大小、mtime差异均为0。训练8337+内部验证1625窗口元数据除路径外逐字段一致；正式1860pair未变；实际加载训练/验证/正式评测首尾样本通过。89557、B0c、teacher、LPIPS哈希通过。原Python3.11.15/torch2.7+cu126、全部8卡CUDA运算、固定gsplat加载、真实Renderer前向及Membership反向通过；目标CPU测试、共享解冻契约、LPIPS同图零距离通过。迁移只做路径适配，源原始字节副本在assets，原seal与新seal均保留。

读migration/MIGRATION_SUMMARY.json、TRANSFER_COMPLETE.json、ADAPTATION.json、DATA_ASSET_VALIDATION.json、RUNTIME_CUDA_RENDERER.json和SWITCHOVER.json。不要把原240的validation/ASSETS.json路径视为105当前路径；迁移资产收据是105依据。所有写入与cache/tmp均在当前根。

## 有效执行与启动故障

当前用户级服务`ugo-m105-20261208.service`，一次接收核对MainPID3876061、active/running（11:16:52）。SUBMISSION_M105.json记录服务。首个普通后台Popen启动收到SSH会话清理SIGTERM，正式训练0更新；日志和提交收据归档migration/failed_launch1，不能误判为模型错误或继续等待旧PID3873525。

修复为systemd用户服务并用前台systemd-run --wait连接维持登录，不做进度轮询。当前Codex执行会话13768只等待服务结束，不是轮询器；不要随意终止等待连接或logout用户。105无Slurm，先用systemctl --user show/status或PIPELINE_EXIT.json、PIPELINE_STAGE.json核对实际状态。不要重复运行launch脚本。若将来连接丢失且进程停止，先保存日志、核对checkpoint/阶段，再恢复，禁止从头重复已完成训练。

## 尚未核实

完整U0原B0c两帧/各组首帧精确GPU门禁、四组三步训练门禁、正式训练和评测尚未核实；服务active仅代表接收。已停止轮询，用户下一次检查再核对service/PID、pipeline_m105.err、PIPELINE_EXIT/STAGE和各阶段收据，不为了等首步持续读取日志。

顺序：原runtime gate→U0-U3各三步smoke→verify→U0 train/eval→U1 train/eval→U2 train/eval→U3 train/eval→summary/publication snapshot。模型、冻结范围、89557+B0c初始化、原Loss和4172更新/组、1860窗口/组不变；无Retokenization、无Oracle。源协议PROTOCOL_ZH.md中旧排队资源说明由本105迁移记录覆盖。

## 下次检查

1. 查看当前服务、PIPELINE_STAGE/EXIT和日志，错误先定位、保存、独立修复。无需反复查询240旧90046。
2. 核对validation/RUNTIME_rank0..7、U0-U3的TRAIN_rank0..7、GPU_GATE_COMPLETE，正式run/U*/4172步、冻结不变和8rankhash一致。
3. 每组evaluation/run/U*/1860报告及完成收据、results/SUMMARY/RESULTS/COMPLETE。保留局部Mask/类别/GT召回/可靠Query与ID改变的区别；按物理scene聚类，不基于正式集调参。
4. GitHub同U分支research/reconstruction-guided-understanding-20261208，迁移独立目录research/reconstruction_guided_understanding_20261208_m105_v1；240原U目录保留。本机现有凭据推送，不向服务器复制凭据，不发布权重/数据/环境/optimizer。

RIA清理与B0c保留记录来自原cleanup收据；105的reference/B0c.pt独立副本可严格加载，B0c原件仍在240。240源U与所有Retokenization目录未删除。下一步等待用户检查；本次不声称完整实验成功。
