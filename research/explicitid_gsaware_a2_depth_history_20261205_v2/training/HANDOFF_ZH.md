# v2交接

本版按用户最新配方修正未训练的v1；逐项源码依据和差异见[RECIPE_COMPARISON_ZH.md](RECIPE_COMPARISON_ZH.md)。

实际入口：source/streamid/train_distilled.py；CPU验收validate_recipe_cpu.py及RECIPE_CPU_VALIDATION.json；正式训练前必须通过8卡真实GPU preflight和verify_preflight.py。preflight_then_train.sbatch依序运行短测、生成GPU报告、fresh正式训练，失败不进入训练。未生成preflight/RECIPE_GPU_GATE.json前不宣称GPU已验证。

全A2超点（含未覆盖XYZRGB）+特征条件Stuff；无100槽补位。RGB五对等权，Depth三对MSE等权×0.1、detach=False、top30%有效教师置信度、无alpha或平均深度归一化；两个非重复全局Context Mask对沿用BCE/Dice/因果mapping和语义权重。训练相机不改；评测默认预测Novel相机、因果重复Context一致取scale1，保留gt_aligned入口。

固定1024×16/帧、ExplicitID阈值、GS-aware、原8337窗口/4epoch/4172更新，8卡4090，默认仅JSONL。旧目录未改。提交编号与调度状态随后记录于SUBMISSION.json，不把静态快照视作实时状态。
