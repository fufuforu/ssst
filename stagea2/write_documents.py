"""Render actual A2 CPU findings and explicitly pending controls into six reports."""
import json,shutil
from pathlib import Path

def main():
    repo=Path(__file__).resolve().parents[1];root=repo/'experiments/stage_a2_structural_20261123_v1';out=root/'cpu_v1';docs=repo/'docs/stage_a2_structural_20261123_v1';docs.mkdir(exist_ok=True)
    s=json.loads((out/'SUMMARY.json').read_text());tests=json.loads((out/'PRIMARY_CONDITIONAL.json').read_text());probes=json.loads((out/'LOSO_PROBES.json').read_text())
    def val(k):
        r=s[k];return f"{r['mean']:.8g}，95% CI [{r['ci95'][0]:.8g}, {r['ci95'][1]:.8g}]，Token中位数 {r['median_token']:.8g}"
    plan='''# Stage A2 研究方案与审计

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
'''
    metrics='''# Stage A2 结构与基元不足指标

## 来源与支持

Predicted仅指Context RGB、预测点云及已有GS可导出的候选量；Oracle字段独立标记。历史候选选择曾用Novel误差/GT边缘，故即便特征可前馈计算，当前62样本也不是推理分布的无偏样本。尤其历史实际Context贡献、纹理归因、有效GS数以及由它们加权的结构域使用GT Context相机；当前CPU特征属于预测几何+Oracle相机支持的混合代理，不能冒称严格可前馈。

实际贡献质量w为真实光栅器alpha*T对Context像素求和，按所属Token的64GS取得，不能用opacity替代。按w归一化，ESS=(sum w)^2/sum w²；有效GS阈值为积分贡献>1e-4，需与连续ESS并列看待。Novel贡献只用于研究/可见性审计，不能输入预测探针。

三种域分别保存：anchor/4最近64预测点；所属GS的加权中心/协方差；贡献加权GS各取8近邻预测点的并集。第三种是“由真实GS积分贡献加权的空间近邻代理”，不是逐像素贡献反投影的真实表面域。报告anchor与代理域Jaccard、anchor到贡献中心距离、GS到预测点距离。不能由anchor KNN排除所属GS。

## 稀疏结构代理（实际已算112个）

预测云每点12邻域PCA，最小特征向量为无朝向法向。可靠度=(λ1−λ0)/λ2，>0.1为候选可靠法向。局部无朝向二阶矩M=sum(w nnᵀ)；normal_diversity=1−λmax(M)。主要结构代理structural_proxy=normal_diversity×可靠法向质量占比。法向可能受稀疏采样、断层与错误几何污染。

保存邻域法向变化、全局/邻域变化比、单平面λ0/trace、确定性空间二聚类的次模态质量、中心分离/点间距、两个拟合平面的夹角及残差降低比例。二聚类总能降低残差；曲面亦可能有高法向分散，均不能直接判为多表面。全局法向大而邻域变化低可能为平滑曲率，但仍无可靠硬分类。所有Token保留uncertain/continuous_proxy_only；C1–C4仅为样本中位数分组，非真实结构类别。

GS中心分散/平面残差用于描述GS分布，不能等同几何真值。本版未把Gaussian旋转轴作为表面法向，也未声称完成真实表面模态计数。

## Primitive Insufficiency候选（实际已算112个）

在上述近邻表面代理点上，计算到有效GS中心的距离，以max(云局部最近邻间距，贡献加权GS最大轴尺度均值)归一化；coverage_gap_proxy为归一化距离>2的加权比例。另存平均距离/云间距、尺度/云间距、低贡献比例、ESS、有效GS数与贡献熵。支持由已有GS近邻构造，会低估远离GS的未覆盖面；三维中心距离不是投影覆盖/footprint，不能当作GS不足真值。

不使用Densify收益定义任何特征或C组。RGB误差只作协变量；Context梯度只作外观/困难度控制。残差-覆盖空间关联、真实投影footprint、GS重复空间率和真实表面面积密度尚未计算，不能冒称已测。

## Oracle与后续稠密捕获

当前Oracle仅历史Novel GT depth edge attribution、Novel error与GT相机定义的评价mask。没有新GT法向、mesh多表面或上游几何误差真值。图5中GT Depth明确标注不可用。

已实现待GPU执行：捕获完整Context预测点图、depth、confidence、c2w；GT depth及相机另存字段。预测几何域使用预测Context相机渲染贡献图，Oracle使用GT相机/有效GT深度。邻接点差叉积估法向，剔除无效点及>5%相邻深度跳变；深度跳变阈值.015 public=0.1米。各视角深度只在各自图像求边缘，法向/点在第一Context统一空间汇总，绝不混合不同相机原始深度。GT深度只能说明可见首表面，不能恢复完全遮挡层。GT坐标物理单位×.15；预测图已为public单位。

待执行稠密法向统计不等于可信多表面标签；仍需Oracle一致性、正常/曲面/多平面反例与阈值敏感性。单独保存测量不足/空mask，不填零收益。
'''
    controls='''# Stage A2 因果与资源控制

## 已有Stage A的混杂

|组|Token|GS|自由标量|
|---|---:|---:|---:|
|L0|1|64|1472|
|L1 / copy|2|64|9664|
|L2|1|96|2208|
|L3 / copy|2|96|10400|

优化均Adam lr=.01、clip_norm1、64步，但参数数目、初始渲染、latent可训练性不同。相同学习率/步数不能消除预条件、梯度剪裁和参数化差异。原Split重放Decoder后只替换目标GS，背景GS冻结；重聚合没有证明比复制更好。

## 新针对性控制：实现完成，GPU结果待完成收据

每房间1Token，共8个，由房间序号交替选择最高结构代理、最高coverage−structure代理，不使用收益排序。相同B1、冻结所有网络、同Context2/Novel4、冻结mask，P0、16步、64步并列；只优化Context。自动保存轨迹、端点参数、图像、实际GS贡献与独立Novel损失。不把优化帧当独立测试。

|组|最终descriptor组织|GS|latent自由度|残差自由度|总数|
|---|---|---:|---:|---:|---:|
|K64|固定1份|64|0|1472|1472|
|D0_single64|1份完整可调|64|4096|1472|5568|
|D1_independent64|2份，各一半交替通道可调|64|4096|1472|5568|
|D2_single96|1份完整可调|96|4096|1472|5568|
|D3_independent96|2份，各一半交替通道可调|96|4096|1472|5568|
|S_shared64|共享同一完整delta，复制条件的恒等对照|64|4096|1472|5568|
|G96_full|固定条件|96|0|2208|2208|
|G96_matched|固定条件|96|0|1472|1472|
|R64|固定条件，初始中心向最近预测面移25%|64|0|1472|1472|

1-Token完整几何/外观latent各2048；2分支每个各1024可调，交替通道掩码。96GS的1472残差经固定seed正交96×64矩阵扩展，rank64；64GS使用单位基。标量数目严格一致，但latent通道/残差可达函数空间不同。这只能做预算敏感性，不能声称公平因果识别或恢复真正网络Token拆分。

原64GS的anchor/radius及复制descriptor保持，原slot顺序不变；64GS各组P0精确回放校验。新96复制前32slot，用稳定logit alpha拆分，加0.001radius的反向对称微扰破除重复对称。alpha组合恒等式只在理想点alpha成立，光栅footprint/遮挡仍可能变化，故96组P0必须实测，不能声称完全保留渲染。

R64仅改初始位置25% toward predicted nearest surface，保留原属性；P0当然变化，P1和原起点及自身P0都需报告。若R64接近G96，也只能说明该布局替代解释可行，非普遍证明数量充足。

S_shared64与D0应等价，是实现/分组恒等门禁，不是独立学术实验。D1/D3不重新聚合，也不重放1025Token交互Decoder，故不能用它们支持独立场景表征机制。真正Decoder结构变化的净效应、完整重聚合且预算匹配、初始化/种子敏感性仍未完成。

## 统计限制

主检验4项分别做BH校正；探索30项另成一族。回归采用房间固定效应、每房间等总权重，控制原始P0 RGB MSE、Context高频、log贡献、log有效像素、有效GS数及另一候选轴。房间Bootstrap2000次；wild-cluster null符号枚举2^8=256，属于小簇参考近似，不是精确随机化因果检验。8房间不足以解决所有混杂，参数量本身无Token间变异，旧结果回归不能控制掉它。

匹配只在同房间，以标准化协变量RMS距离贪心无放回配对；报告0.5/1/1.5阈值及平衡。阈值1.5的正结果存在像素数不平衡，不能择其显著结果。LOSO所有标准化/拟合仅在训练房间，固定ridge=10不调参，CPU探针使用Context/预测/GS的混合候选输入，但历史归因依赖GT Context相机，因此不是严格前馈验证；新稠密探针另以预测相机重算贡献、纹理及有效GS数，排除旧coverage代理。评价当前留出房间的Stage A机制收益，非新前馈网络性能。
'''
    results='# Stage A2 实际结果\n\n状态：CPU复用分析已完成；新增GPU机制/稠密Oracle结果尚不可用。8房间、16窗口、112候选、62完整，49空mask及1支持不足；未填补跳过收益。\n\n## 复算已有干预\n\n'
    for k in ['delta_T','delta_G','delta_TG','copy_advantage','joint_minus_split','descriptive_interaction']:results+=f'- {k}：{val(k)}。\n'
    results+='\n均值为房间均值等权，CI为5000次房间Bootstrap（seed20261123）。与Stage A的10000次CI略有Monte Carlo差别；同一训练/适配种子，不能覆盖种子不确定性。\n\n## 主要条件关系\n\n|特征→收益|每SD系数|房间Bootstrap95%CI|wild p|BH q|\n|---|---:|---|---:|---:|\n'
    for t in tests:results+=f"|{t['feature']}→{t['target']}|{t['coefficient_per_sd']:.7g}|[{t['ci95'][0]:.7g},{t['ci95'][1]:.7g}]|{t['wild_cluster_p']:.4f}|{t['BH_q']:.4f}|\n"
    results+='''
结构代理与覆盖代理相关r=0.1355；中位分组C1/C2/C3/C4分别12/12/19/19 Token，覆盖6/6/7/8房间。覆盖代理中位数仅0.003232，分组不意味着高组存在真实容量不足。30项探索检验最小q=0.3125，无q<.05；指标丰富不构成证据。

## 匹配反例与敏感性

结构高−低组的Split相对Densify优势：宽阈值1.5时23对/8房间，+0.00179388 [0.00071976,0.00296511]；阈值1时20对/8房间，+0.00228875 [0.00080745,0.00374670]。但有效像素SMD分别0.480、0.463，覆盖代理也不平衡。更紧阈值0.5时10对/8房间，+0.00134449 [−0.00015568,0.00361538]，区间跨零，像素SMD仍0.169。正向探索信号不稳健，不能忽略，也不能认定H1。

覆盖高−低组Densify收益：阈值1.5为16对/7房间，+0.00001170 [−0.00009243,0.00012084]；结构SMD=0.672，失衡明显。阈值0.5仅3对/2房间，证据更不足。没有“单一结构但GS不足”的可靠匹配证据。

## 新GS利用与初始化

L2新增32在P0/P1分别占局部Context实际alpha*T质量29.58%/27.28%；P1平均23.54个新增GS贡献>1e-4。整个96GS的P1低贡献比例23.71%、ESS17.26。它们被利用，但贡献不等于不可替代的新信息，也不代表解决了局部错误。

L0的P0→P1房间均MSE降低0.00293185；L2为0.00290652。L2 P0比原基线损失增加0.00000402，P1相对L0下降约−0.00002936。不能仅用冷启动解释所有现象，也不能断言64GS已足够；前32克隆、固定头、错误几何、有效密度、优化参数化均未排除。

Split重聚合P0比原基线改善0.00055211、copy改善0.00006014；二者初始条件已不同。P1真实重聚合减copy的均值为负、CI跨零；不支持“独立场景特征是优势来源”。

## LOSO混合信息候选策略（尚非严格前馈）

历史Context纹理/贡献/有效GS探针（归因含GT Context相机）房间平均准确率63.33%，相对总选Split策略MSE收益−0.000000266 [−0.000000799,0]。加入结构、覆盖、尺度代理后准确率62.81%，相对总选Split为+0.000004631 [−0.000004595,0.000013963]。不是可靠策略改进，且含Oracle相机支持，不能只报准确率支持联合分配。严格预测相机的前馈输入探针尚待新捕获。

## 可见性审计

有效/跳过组的房间均结构代理0.15585/0.11929、覆盖代理0.14399/0.17135、有效GS数53.83/49.62、GT边缘归因0.10005/0.05552。当前代理并未显示跳过区域必然更高多表面；也不能排除这种偏差，因为预测结构尚未用Oracle校准。两个子组CI不能当独立差异检验。anchor与贡献加权空间域Jaccard分别0.449/0.348，支持域不一致明显。

原门禁要求所有6视图mask非空，可能排除合理的部分可见区域。已实现待捕获的至少1 Context且1 Novel非空审计；放宽后需只对有效视图评测、固定mask及重新定义estimand。当前不修改已完成探针或补造跳过收益。

## 图表与未完成项

cpu_v1下FIGURE_1/2按原始P0误差着色，条件效应以PRIMARY_CONDITIONAL.json为准；FIGURE_3展示二维收益、FIGURE_4为C组4臂MSE及房间CI。FIGURE_5_0–3包含GT RGB、预测depth/RGB/error、固定mask、正确坐标anchor及贡献着色GS；类别是低/高代理、覆盖候选与两者非正，未冒充已验证的单平面/多表面实例。GT depth缺失明确标注；可视化二维GS x/z不是投影footprint。初始化/利用率另图保存。

稠密预测/Oracle比较、GT上游几何误差、真正多表面标签、均参数GPU控制、GS重布置、受控渲染与独立房间扩展未完成。GPU_COMPLETE.json不存在时，不得引用待提交组为实验证据。
'''
    analysis='''# Stage A2 机制、反证与结论

当前拒绝把“多表面应加Token、单结构基元不足应加GS”作为已证实结论，也不据此开发Bottleneck-Aware分配网络。这是拒绝当前证据支持该论断，不是统计上证明H1/H2普遍为假。

1. **结构多样性是否影响Split边际收益？** 未建立可靠关系。主要连续条件检验CI跨零、q≈.797；宽匹配有正信号，收紧后不确定，且可见性/像素平衡不足。稀疏结构指标尚非真正多表面真值。
2. **GS不足是否影响Densify收益？** 当前覆盖候选与收益条件系数为负且不显著，匹配也跨零。没有可确认的GS数量瓶颈标签。
3. **两种瓶颈是否需要两种资源？** 最关键的交叉证据不存在：没有经Oracle确认、几何可靠、布局对照不能解释、资源匹配后仍稳定偏好GS的“单结构但基元不足”群体。已有9个仅GS正的符号样本不是真实瓶颈证据。H1/H2接受标准均未满足。
4. **Split优势来源？** 独立条件重聚合未优于copy；旧Split拥有额外8192个latent自由度，且anchor、slot、Decoder回放和初始化变化混合。当前无法分解Decoder/参数量/优化贡献。最终latent进入冻结线性头，额外latent可表现为相关的GS属性更新，不能将此直接等同新增独立场景理解。
5. **Densify无收益因数量足够或利用不足？** 新GS贡献约27.3%，排除“全部无有效贡献”的强说法；低贡献比例、重复克隆和ESS仍提示利用质量问题。尚不能区分已足够、几何错、布局/尺度/属性不当或优化路径不佳。需要R64及均自由度对照。
6. **Context能预测资源选择？** 混合信息探针未可靠超过总选Split，且历史归因含GT Context相机，严格前馈版本尚未验证。当前不可用。LOSO按房间严格划分，但仍是小样本、选择偏差和同一训练种子上的探索。
7. **两者都无法改善的区域？** 17/62（27.4%）相对已适配L0均非正，仅为符号描述，没有逐Token显著性；不代表原始基线无法改善。可能来自错误几何、不可见表面、条件特征、布局、mask与优化饱和；没有GT误差诊断就不能指定原因。
8. **足够支撑Bottleneck-Aware Token/GS Allocation？** 不足。当前应保留假设，拒绝方法设计的肯定性前提。先完成测量校准与少量机制控制；只有独立房间、Oracle支持和严格资源/初始化控制相容，才升级为可预测资源瓶颈。

两种代理相关性不高只说明统计维度可分，不说明存在真实可分瓶颈。CI跨零也不证明零效应。机制探针使用Context TTO，不能冒充前馈性能；Novel4独立于适配，但候选选择使用了Novel误差，限制外推。

受控场景支持条件尚未完成，因此即使后续小样本GPU出现显著，也应先检查自由度可达空间、初始化和复制/布局反证，而非宣布H1/H2成立。
'''
    handoff='''# Stage A2 交接

分支 `research/stage-a2-structural-20261123`；代码 `stagea2/`；运行根 `experiments/stage_a2_structural_20261123_v1`；本目录六份文档为当前CPU证据。不要与Stage A全局A2预算组混淆。

## 数据与复现

源Stage A：`experiments/stage_a_20261123_v1/local_counterfactual_v3_stable_alpha`，只读。B1 checkpoint：`experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/train/checkpoint_final_live.pt`；SHA256 `f9c83556bf9e8e33c832b79b2efeba6e942dd4fda8f3807861464a3bb0bf4f89`。CPU复用未重新读取大模型checkpoint；源文件逐项hash在PROVENANCE.json，GPU启动重新验证checkpoint及Stage A封存源码清单。

Python `/space/mawb/anaconda3/envs/tokengs/bin/python`。CPU命令：`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .../python -m stagea2.analyze --source experiments/stage_a_20261123_v1/local_counterfactual_v3_stable_alpha --out <新的独立空目录>`。程序拒绝覆盖；匹配敏感性 `python -m stagea2.sensitivity --out <CPU输出目录>`。文档 `python -m stagea2.write_documents` 只生成当前CPU文档，GPU后需据实更新。

关键文件：CANDIDATES_112.csv（含跳过原因）、TOKEN_METRICS_AND_GAINS_62.csv、INITIALIZATION_AND_UTILIZATION.csv、SUMMARY.json、PRIMARY_CONDITIONAL.json、EXPLORATORY_CONDITIONAL.json、MATCHING[_SENSITIVITY].json、LOSO_PROBES.json、PROVENANCE.json及全部PNG。CSV/JSON与原始图保存在独立实验目录（gitignore），文档目录附轻量统计快照；不可用缺失GPU结果替代它们。

## GPU任务

`controls_v1/run_config.json`为8个按特征选定Token、checkpoint和隔离策略；`source/`快照、SOURCE_SHA256SUMS、CHECKPOINT_SHA256、run.sbatch可复现。新任务读取旧模型封存快照，不导入当前工作区的既有未提交模型修改。具体作业号/状态以SUBMITTED.json为准，若尚不存在则未提交，不猜测。

任务：1GPU，8CPU，96GB，8小时上限，排除3dimage-12/13；16窗只读几何前向捕获，8Token×9控制×P0/16/64步，完成后同进程汇总，不额外提交重复报告任务。输出DENSE_EVIDENCE.pt、DENSE_METRICS_112.csv、CONTROL_RESULTS.csv、每臂轨迹/参数/图像/贡献、GPU_COMPLETE.json及CONTROL_SUMMARY.json。只有GPU_COMPLETE=PASSED才能称新实验完成。RUNNING不等于前后向已验证。

遵守 `/space/mawb/AGENTS.md`：提交后一次有界状态核对即停止；用户通知完成后再检查。不要持续监控，不修改87011/87015，不重新提交仍在运行或已有STARTED的任务。故障应保留部分日志，修复后创建controls_v2等新目录，不能覆盖。

## 后续验收

先检查源码hash/模型状态一致性、64GS P0回放、非有限梯度门禁、Context与Novel分离、9组参数数量及共享条件恒等性；再看匹配四臂/重布置的房间CI、16/64步敏感性与新GS贡献。核对稠密预测/Oracle是否比稀疏代理可靠；稠密采样法向仍不是mesh真值。分离低可见性候选、不能把空mask收益当零。

只有测量/机制结果相容后才扩展独立房间或受控渲染。当前六份文档明示未完成项目，不能宣布整个Stage A2任务的科学验证已完成。
'''
    for name,text in [('PLAN',plan),('STRUCTURAL_METRICS',metrics),('CAUSAL_CONTROLS',controls),('RESULTS',results),('ANALYSIS',analysis),('HANDOFF',handoff)]:
        (docs/f'STAGE_A2_{name}.md').write_text(text)
        (root/f'STAGE_A2_{name}.md').write_text(text)
    stats=docs/'statistics';stats.mkdir(exist_ok=True)
    for filename in ['CANDIDATES_112.csv','TOKEN_METRICS_AND_GAINS_62.csv','INITIALIZATION_AND_UTILIZATION.csv','SUMMARY.json','PRIMARY_CONDITIONAL.json','EXPLORATORY_CONDITIONAL.json','MATCHING.json','MATCHING_SENSITIVITY.json','LOSO_PROBES.json','PROVENANCE.json','EXAMPLES.json']:
        if (out/filename).exists():(stats/filename).write_text((out/filename).read_text())
    (docs/'ARTIFACTS.md').write_text('完整PNG/CSV/JSON：[实验目录]('+str(root)+')。所有新GPU结果待完成收据核实。\n')
    print(docs)
if __name__=='__main__':main()
