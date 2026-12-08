# U系列迁移至105：执行与回退约束

源：`mawb@192.168.1.240`，U实验`/space/mawb/reconstruction_guided_understanding_20261208_v1`，源作业90046。目标：`mawb@192.168.1.105`（hostname3dimage-5），独立根`/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1`。

用户明确授权迁移尝试。105无Slurm，8×RTX3090、驱动550.76、主机内存503GiB，磁盘初始剩余752GiB。GPU0初次检查有约1.1GiB占用但无可见PID，未杀任何进程；必须由真实CUDA/完整模型GPU门禁验证容量。源90046在确认PENDING后暂挂，防止两边重复训练；迁移失败可release恢复原作业。

## 迁移内容与原始数据保护

使用105已有SSH认证直连240，不复制凭据。源目录只读，240仅在独立ugo_migration_105_20261208写清单。105所有代码、数据、模型、环境、日志和tmp/cache写入目标根；不写别人的目录，不在全局/space创建映射，不改变HOME或CODEX_HOME。

按原9962训练/内部验证窗口以及1860正式窗口，复制实际引用的RGB、panoptic、depth、extrinsic/intrinsic、数据audit与固定pair清单，保留源mtime；原数据只读。搬运原Python3.11/torch2.7环境、89557模型、teacher、SAM、SAM缓存及其固定hash收据、固定gsplat CUDA扩展和LPIPS原权重。不是重新采样数据或替换模型。

原字节副本保存在`assets/space/mawb/...`；实际运行代码在目标根。绝对路径在运行副本内重定位，保留原源码与原seal，以及path-only diff/hash收据。训练清单和audit的路径字段在migration下派生副本更新，原窗口ID/顺序和所有其他元数据保持相同。eval数据audit中的frame字节大小与mtime保持相同。不得为迁移方便放宽来源哈希或原门禁。

## 验证与切换

1. transfer_m105.py逐清单rsync，全部大小/mtime检查，保留transfer.log与可恢复partial，不静默跳过文件。
2. adapt_m105.py创建运行副本和只含路径变化的manifest/audit，原字节复制保留。
3. 目标环境实际torch/CUDA8卡kernel、固定gsplat加载、真实Renderer前向与Membership反向；不自动重新编译或换算子。
4. 训练/评测端点实际加载、窗口逐字段一致、89557/B0c/teacher/LPIPS哈希、目标CPU数值测试。随后完整8rank U GPU/runtime与三步训练门禁。
5. 仅环境/数据/Renderer验证通过后取消已hold的240作业90046，保存切换收据；105以单实例锁启动唯一流水线，不再释放旧90046。若105环境不兼容，保留失败收据，release源作业，清楚记录哪个目标有效。

105完整模型门禁和正式训练由同一个后台流水线顺序执行；PID启动只代表接收，不等于GPU正确性通过。按现有偏好只做一次有界启动核对，之后不轮询训练、GPU门禁或首步。可在迁移兼容性测试阶段完成必要验证，不把未验证状态冒称正式完成。

## 结果与归档

方法、冻结范围、U0-U3初始化和原训练/评测预算均不变。GPU型号统一为105的3090，保留与源A6000/4090潜在数值/性能区别说明，主要看本轮U0公平对照。首帧及U0原B0c精确门禁不放宽。

源、目标的SUBMISSION/迁移切换/资产hash/代码diff/验证/日志与后续结果均可追溯；GitHub同U分支新增迁移目录或迁移收据，不覆盖源封存。原Retokenization作业与文件不修改，不删除240原实验备份。B0/B0c与RIA清理收据继续保留。

最新切换：2026-12-08 11:12取消源90046，零训练更新；105普通后台首次启动被会话SIGTERM中止，已保留failed_launch1。当前用户服务ugo-m105-20261208.service配合前台systemd-run --wait保持连接，11:16:52接收active/running。完整U GPU门禁/训练尚未核实，停止轮询。
