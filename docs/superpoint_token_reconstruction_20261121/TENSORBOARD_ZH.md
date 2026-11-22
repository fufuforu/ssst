# B0 Epoch4、B1、B2 TensorBoard 对比

入口：<http://192.168.1.240:6006/#timeseries>。Runs筛选输入`SPToken_B[012]`，选择三个run（界面可能自动附加`/.`）：

- `SPToken_B0_baseline_epoch4`：已有正式B0的原始4Epoch训练日志，完整4172条。通过新目录中的事件文件符号链接读取，原始日志和checkpoint未修改。
- `SPToken_B1_superpoint_init`：本次B1的正式训练日志；不混入smoke日志。
- `SPToken_B2_local_support`：本次B2的正式训练日志；不混入smoke日志。

现有TensorBoard 6006中的62个其他run别名均保留。配置、原命令和新PID见TENSORBOARD_REGISTRATION.json；HTTP已验证B0比较run真实暴露以下训练标签。

## 训练曲线

同名标签可叠加：`train/loss_recon`、`train/psnr_context`、`train/psnr_novel`、`lr/native`。横轴使用Step；1043 updates为1Epoch，4172为4Epoch。B0的曲线现在已有完整4Epoch。B1/B2的曲线在各自正式训练开始并写入事件后出现；空日志目录不代表0分，也不生成虚构指标。

`train/psnr_novel`统计训练批次中用于监督的Novel target RGB，不是独立验证集结果。`train/loss`还含理解分支损失，重建对比优先看`train/loss_recon`。

## Epoch4独立评测点

B0评测复用已有Epoch4权重，一次前馈生成GS并在同一正式验证集（1860窗、312扫描、142物理房间）渲染Context2+Novel4，重新计算指标，不训练、不更新权重。B1/B2满4Epoch后的独立评测使用同一协议。

各组评测成功后，自动将单个Epoch4评测点写入同一run、Step4172：

- `eval_epoch4/novel_psnr`、`novel_ssim`、`novel_lpips`。
- `eval_epoch4/novel_depth_mae_m`、`novel_depth_rmse_m`。
- 对应的`eval_epoch4/context_*`用于辅助判断Context拟合。

这是最终Checkpoint的独立评测点，不是每步验证曲线，也不把它复制到所有训练步。B0新评测与历史PNG/深度对齐结果区分，不混入同一个指标。

自动导出仅运行CPU日志转换，不改变任何训练或评测作业：86823←B0评测86815；86824←B1训练评测86816；86825←B2训练评测86817。源脚本、校验和与依赖记录位于`experiments/superpoint_token_reconstruction_20261121_v1/tensorboard_comparison/`。

导出器检查完整1860窗、每窗2Context/4Novel、无重复视图、arm一致且评测未更新权重，避免将不完整日志展示成最终结果。4项针对性测试通过。
