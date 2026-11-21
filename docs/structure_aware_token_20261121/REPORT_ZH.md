# 当前状态：原型实现，真实训练结果待作业完成

Q1：已审计。原Token有中心、标量radius、显式RGB/visual初始化与隐式feature；中心为a+r×raw XYZ，Child自身scale/rotation独立预测。详见AUDIT_ZH.md。

Q2：B2新增共享R/s与有限局部盒支持，实际控制Child中心；B1为同参数自由残差。盒内补偿仍可能存在，保守支持可能使约束弱，暂不能认定学到几何结构。

Q3：尚无匹配2000步B0/B1/B2的真实指标，不作优劣结论；CSV当前只有表头。作业成功后自动生成Novel PSNR/SSIM/LPIPS、Depth MAE/RMSE与Context PSNR。

Q4：尚无训练后的结构状态，不作平面/线解释；将输出全量训练状态统计与预设窗口真实Token图。无法确认的局部区域不会冠以物体语义。

Q5：CPU测试证明共享状态有实际中心控制及有效梯度；真实RGB下的使用程度、关结构渲染变化与支持内offset补偿仍待训练验证。

Q6：当前不启动完整从零训练。先等Stage B真实结果，满足门槛才建议补配对seed与未用于选择的房间。

Q7：仅增加各向异性anchor不足以确立论文新颖性。当前是Token局部支持参与Child生成的最小研究原型，尚未完成AnchorSplat/Anchor3DGS原文全量比对，不宣称充分区别或首创性。

Figure1仅为方法图；Figure2–4与真实指标须来自作业保存的实际输出，当前不填示意结果。原fresh4和历史诊断文件未覆盖。
