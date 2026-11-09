# SH4官方FoV 1024token2view4epoch：真实描述子GS86适配后重提

用户明确授权修复并提交。原80266在首次完整模型前向时因理解子描述子只支持GS23→14拒绝GS86而失败，0优化器更新，80267–80270取消；原产物全部保留。

新运行目录：`/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/instok_1024_SH4officialFoV_2view4ep_20261108_v3_descriptorfix`
正式run：`/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/instok_1024_SH4officialFoV_2view4ep_20261108_v3_descriptorfix/official`
代码SHA：`f4bede233f9a692b2eb70f061eef48e6c6d770a5`
归档SHA：`cf1b080a60b898841a4124558fdc4fa63981348f9bd4084eee621c4e703a7aed`

修复仅在DynamicPanopticController.gaussian_child_features扩展原有条件：GS23或GS86均提取相同前11维几何参数和前三个DC颜色，转换成原14维描述子输入。高阶SH保留给RGB FoV渲染器。没有新增参数、改变训练预算/初始化/损失/梯度隔离；保持1024token、2view、4epoch/4172更新、4GPU accum2/globalbatch8、配置SH4输出25/实际16参与的官方现状。

针对性CPU验证已完成：用真实DynamicPanopticController方法复现旧GS86异常；将子MLP末层设为非零以避免零残差掩盖错误；原SH1、新SH1、新SH4、显式RGB输出及对应输入/参数梯度逐位一致，非DC系数不进入语义描述子，DC和子MLP有梯度；错误子高斯数仍报错。核心CPU集成测试也调用真实描述子和真实子MLP/Embedding，完整核心前向/反向及子MLP非零梯度通过。之前的描述子测试替身已替换。

CUDA12原生扩展和运行库与上一版逐字节相同；上一版GPU官方FoV前反向/SH梯度/固定单位合同已通过。新完整GPU训练尚未验证。新输出目录fsync读回通过；1338文件运行归档解包/SHA/Git检查通过。

|阶段|新作业号|GPU|CPU|内存|
|---|---:|---:|---:|---|
|smoke|80367|4|16|128G|
|train|80368|4|16|128G|
|export|80369|4|16|128G|
|score|80370|1|8|96G|
|summary|80371|0|2|8G|

严格依次afterok：四卡冒烟通过才开始训练，成功后自动导出原1860窗/312场景、官方11列与Novel4评分、汇总；无自动重试，无旧冒烟权重复用。

分区3090,4090,a6000，单节点4卡，节点池13/14/15/16/20/21。提交后一次有界接收检查：80367–80371均PENDING，尚未分配节点。已停止轮询，等用户通知完成后再检查。

后续先读本次HANDOFF.json、DESCRIPTOR_PREFLIGHT.json、smoke/SMOKE_PASSED、train各rank梯度/更新/冻结/隔离收据及TRAINING_COMPLETE、RESULTS/SUMMARY_COMPLETE。不要重复提交。
