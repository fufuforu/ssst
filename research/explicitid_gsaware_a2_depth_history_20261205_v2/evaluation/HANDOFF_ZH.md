# v2评测入口

模型来自同名v2训练目录。默认预测Novel相机（因果重复Context一致时scale1），另有`evaluate.py --camera-protocol gt_aligned`和`evaluate_gt_aligned.sbatch`，分开写run/run_gt_aligned。两入口同样本/v4指标、Online/FinalScene。Novel只预测相机，禁止进入任务场景生成。本轮未提交1860完整评测。详见训练目录RECIPE_COMPARISON_ZH.md。
