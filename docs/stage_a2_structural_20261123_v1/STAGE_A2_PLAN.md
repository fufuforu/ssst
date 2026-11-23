# Stage A2 研究方案与审计

本阶段检验不同局部瓶颈是否需要不同资源，不预设 H1/H2 成立。科学 Stage A2 与 Stage A 全局预算组“A2=4096×16”不是同一个实验。

## 隔离与资源

分支 `research/stage-a2-structural-20261123`；新增代码 `stagea2/`，新增运行 `experiments/stage_a2_structural_20261123_v1/`。原工作区有6项既有修改，未归入A2实现；模型以 Stage A 已封存快照为准。未重训B1，未覆盖Stage A。

本次一次资源核对：87011运行于3dimage-12，87015运行于3dimage-13，均为8GPU全局训练；下游评测等待依赖。本机nvidia-smi不可用，节点11 SSH认证失败，因此不绕过调度直接启动GPU程序。补充任务申请1GPU，显式排除12/13节点。状态详见独立运行收据。遵守 `/space/mawb/AGENTS.md`：提交后只核对一次接收状态，不等待训练完成。

## Step 0 审计证据

只读源 `experiments/stage_a_20261123_v1/local_counterfactual_v3_stable_alpha`。最新完成边界是 `reports/POSTRUN_AUDIT.md`，旧HANDOFF中“Local尚未完成”的条目已被后续审计取代。

已复用：16窗/8房间，112候选、62完整、50跳过；ALL_RESULTS.csv、GAINS.csv、TOKEN_FEATURES.json、BASELINE_STATE.pt、FIXED_MASK.pt、逐GS真实alpha*T、所有干预图像和轨迹。P1优化Context2，Novel4留出；P0/P1与mechanism/fixedGS分别记录，没有重新执行Stage A干预。

代码 `stagea/run_local.py`、`local_probe.py` 证明：L0只优化64×23残差；L2优化96×23残差；L1额外优化两个2048维几何及外观latent。原Split重选anchor、重新池化、重放冻结Decoder、换slot及独立优化自由度同时变化；复制对照也换anchor，绝非纯表示比较。L3有10400参数。

保存的anchors=内部×4坐标；cloud_points及public GS已经在public坐标。原TOKEN_FEATURES.anchor_public名称具有误导性；A2使用anchors/4，未修改历史数据。稀疏点云不含组织像素、完整预测相机和每Token真实像素几何归属。

## 执行边界

Step1–2实际完成：112候选支持域/结构/覆盖代理；62收益连接；主要条件检验、敏感性、匹配、LOSO策略探针；已有干预初始化及利用率审计；核心图1–4及4例图5。

Step3：实现并测试16窗稠密预测/Oracle捕获、8房间各1Token针对性机制对照。GPU完成前均为待执行证据，不能将CPU合成测试称作真实场景机制结论。

Step4：未扩展独立房间。当前主要关系与策略收益不稳健，先解决测量/自由度混杂，不扩大同房间窗口来制造显著性。

Step5：未执行受控渲染场景。仅做平面旋转与组织法向有效性等程序验证，不算H1/H2受控场景实验证据。

Step6：完成当前证据限定下的否定性/不确定性结论；完整A2因果验证尚未完成。
