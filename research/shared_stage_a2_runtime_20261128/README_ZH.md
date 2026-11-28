# 三个版本共用的A2运行源码镜像

服务器源目录：`/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/stage_a_20261123_v1/A2`。这里保留对应的相对路径，供阅读factory.py中的依赖：

- `B1/configuration.json`：基础构造配置；各版本再覆盖tokens_per_frame、children等。
- `model_code/tokengs`：实际模型源码，包括AnchorQPInstTokAdapted、超点初始化、几何分支、渲染及feature lift。
- `model_code/native_scannet`：实际相机/渲染runtime与原SSIM函数。
- `source/sprecon`、`source/stagea`：实际预算变体和训练支撑代码。
- `model_code/scripts`：从上述包及三个版本生产入口递归收集的静态scripts导入依赖。
- `model_code/third_party`：该快照中第三方源码及已有版权/许可文件。

这些是读取服务器源文件后复制的文本，不修改原目录。没有复制预训练权重、数据、环境或编译产物；动态导入的外部第三方包仍依赖原环境，不能宣称这是完整可部署发行版。GitHub仓库根目录的旧同名模块可能来自不同时间，分析本次版本时以这里的服务器镜像为准。
