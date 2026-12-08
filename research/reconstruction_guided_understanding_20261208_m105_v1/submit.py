import json,subprocess,datetime,hashlib
from pathlib import Path
R=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1')
assert not (R/'SUBMISSION.json').exists(),'Refuse duplicate submission'
for name in ['CPU_VALIDATION','SHARED_SCOPE_CONTRACT','ASSETS','LPIPS_CPU','CODE_VALIDATION']:
    assert json.loads((R/'validation'/f'{name}.json').read_text())['passed'],name
assert json.loads((R/'cleanup/RIA_CLEANUP.json').read_text())['status']=='COMPLETED'
subprocess.run(['sha256sum','--check','--quiet','SOURCE_SHA256SUMS'],cwd=R,check=True)
with (R/'SUBMIT.lock').open('x') as f:f.write(datetime.datetime.now().isoformat())
result=subprocess.run(['sbatch','--parsable','pipeline.sbatch'],cwd=R,capture_output=True,text=True,check=True);job=int(result.stdout.strip().split(';')[0])
snapshot=subprocess.run(['squeue','-j',str(job),'-o','%.18i %.18P %.24j %.8T %.10M %.30R'],capture_output=True,text=True,check=True).stdout
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
receipt=dict(job=job,submitted=now,root=str(R),partition='a6000,3090,4090',GPUs=8,nodes=1,nice=10000,variants=['U0','U1','U2','U3'],train_updates_per_variant=4172,evaluation_windows_per_variant=1860,
    order='runtime gate -> all4 three-step gates -> verify -> U0 train/eval -> U1 train/eval -> U2 train/eval -> U3 train/eval -> summary -> publication snapshot',
    single_allocation_common_hardware=True,GPU_verified=False,training_verified=False,retokenization_job_unchanged=90041,acceptance_snapshot=snapshot,polling_stopped=True,source_seal_sha256=hashlib.sha256((R/'SOURCE_SHA256SUMS').read_bytes()).hexdigest())
(R/'SUBMISSION.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
cleanup=json.loads((R/'cleanup/RIA_CLEANUP.json').read_text())
text=f'''# U系列中文交接：Reconstruction-guided Object Understanding

提交时间：{now}。独立根`{R}`。

## 当前作业与状态

唯一有效作业 **{job}**：一个单节点8GPU流水线，资源范围A6000/3090/4090（用户追加授权），nice10000低优先级，不复制实验。四组在同一实际分配内运行，GPU型号/节点以后以收据为准。Retokenization90041和其他作业未修改、未取消、未抢占。

一次有界接收快照：
```
{snapshot.strip()}
```

GPU门禁和正式训练尚未核实。只有CPU初始等价、生成/反向/监督映射、共同解冻范围、资产和离线LPIPS检查通过，不能把PENDING/RUNNING等同GPU成功。已停止轮询；依据/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/AGENTS.md“提交后只做一次有界状态核对”，等用户通知后再检查。

## 方法与公平边界

先读PROTOCOL_ZH.md、REFERENCES_ZH.md、EXPERIMENT.json、validation和cleanup收据。

从89557正式step4172加载；身份仅使用RIA **B0c** 最终head，全部冻结。不继承B1/B2/B3。U0-U3共同微调objects四层Decoder、ClassHead、Membership两投影和logit_scale；原SAM/superpoint初始化与其他理解适配冻结。所有重建/GS Decoder/相机深度/StreamVGGT/原OME/GroupEncoder冻结。U1 Query在分类和Membership之前读取历史Token，U2软回渲补全，U3由历史+当前支持生成至多16个额外Query；无历史回退原路径，不继承ID，原NMS/竞争/NEW保留。

训练历史也来自预测RGB-only场景，不把GT标签注入新模块。新增Query通过当前source provenance接受原A2 many-to-one监督，原系数不变，无新Loss。只使用2Context+2Novel、8337训练窗口、4epoch、8rankbatch8、seed42、4172步/组；正式1860窗口2Context+4Novel。RGB等冻结常数Loss不做无效反向，Novel/global mask与ID原Loss继续向理解提供梯度。单seed/两Context边界保留。

## 流水线

pipeline.sbatch：封存核验→8rank真实RGB gate（U0对原Model+B0c两帧精确重放、四组首帧无历史一致）→U0-U3分别三步梯度/冻结/新模块/回读/自由推理预检→verify_gate→逐组正式训练与评测→summarize→publish_snapshot。预检权重不作为正式起点。第一次实际GPU吞吐尚未知，不保证完成时刻。

每组run/U*/CHECKPOINT.json指向已提交恢复点，仅保存可训练Objects+ZeRO各rank optimizer/RNG。中断按step/epoch/offset恢复，不从头追加训练。完成需4172步、冻结摘要不变、8ranktrainable权重hash相同与最终文件hash。若工程失败，先保存现场定位，禁止修改已运行封存源码或因缺结果重复训练。

## 检查清单与结果

下一次检查原作业{job}的sacct/日志、validation与run/evaluation下FAILED。RUNTIME_rank0..7、U0-U3的TRAIN_rank0..7、GPU_GATE_COMPLETE必须passed；各run/U*/COMPLETE与8rank收据、eval每组COMPLETE_rank0..7和1860逐窗记录必须齐全。每组输出Online/Final及Context/Novel/All6原PSNR/SSIM/LPIPS/mIoU/T-mIoU/T-SR，局部Mask/GT候选召回/分类/可靠Query、遗漏/碎片化/误合并、NEW P/R、时延/显存。

重点比较U1-U0、U2-U1、U3-U2的**当前帧局部理解**，不能只据ID变化或额外Query数量判成功。unknown、GT缺历史候选和生成候选独占召回分别记录。软回渲不是硬GT，预测几何误差仍可能伤害结果。原始trace与训练/评测JSONL保留。

最终results/SUMMARY.json、RESULTS_ZH.md、COMPLETE生成后，再独立审核覆盖/指标/冻结/参数变化，人工补充中文结论；代码生成报告不能直接当最终审核。资源切换可能影响相对89567绝对重放，以本轮U0为公平参照，不擅自放宽门禁。

## RIA清理与保留

已删除{cleanup['deleted_files']}个明确无用文件；净逻辑释放{cleanup['net_logical_bytes_released']}字节（约2.85GiB），细节cleanup/RIA_CLEANUP.json逐文件记录。B1/B2/B3的最终head与逐窗预测删除；联合恢复点先完整导出B0c参数/optimizer/各rank RNG并回读验证后才删除。

B0c原件`/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/ria_20261207_retry1/checkpoints/B0c.pt`与新任务副本`reference/B0c.pt`均保留，SHA `7535af376f2678c0a6ba12eb795362f0fac9d0de9090b5d21bc5645793db51f2`；B0c独立恢复在原root/run/B0c_recovery。B0原89557模型及89567结果、B0/B0c预测、全部RIA诊断trace/逐窗JSON/报告/配置/必要验证/源码交接都保留。用途不明的缓存未删；不删除共享环境、数据和任何Retokenization文件。

## GitHub

独立分支research/reconstruction-guided-understanding-20261208，目录research/reconstruction_guided_understanding_20261208_v1。本次发布代码/协议/CPU验证/清理收据/提交交接，不发布未完成最终成绩。最终生成publication/staging后，用户检查时审核并用本机现有Git凭据同步结果，无需重复询问授权。服务器无push凭据，不向服务器复制凭据；不上传权重、optimizer、数据、环境或大量逐窗文件。
'''
(R/'HANDOFF_ZH.md').write_text(text)
(R/'README.md').write_text('# Reconstruction-guided Object Understanding\n\nRead PROTOCOL_ZH.md, REFERENCES_ZH.md and HANDOFF_ZH.md. U0 is the matched understanding-finetuning control; U1 refines queries with prior scene tokens; U2 adds soft prior-instance reprojection; U3 generates current-supported history queries.89557 reconstruction and B0c ID are frozen. No retokenization or oracle experiments.\n\nCurrent job'+str(job)+'; source seal and GPU gates govern training. Training/evaluation are not complete at submission. Cleanup receipts preserve discontinued RIA provenance and standalone B0c.\n')
print(json.dumps(receipt,indent=2,ensure_ascii=False))
