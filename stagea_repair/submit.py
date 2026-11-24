"""Replace only pending faulty reports after accepted replacements; retry failed read-only GPU job."""
import subprocess,json
from datetime import datetime
from zoneinfo import ZoneInfo
from stagea_repair.prepare import REPAIR,ROOT,read,write

def submit(path,dep=None):
 command=['sbatch','--parsable']
 if dep:command+=['--dependency=afterok:'+dep,'--kill-on-invalid-dep=yes']
 return subprocess.check_output(command+[str(path)],text=True,timeout=30).strip().split(';')[0]
def main():
 assert not (REPAIR/'SUBMISSION_PROGRESS.json').exists();assert read(REPAIR/'PREPARED.json')['status']=='SEALED'
 subprocess.run(['sha256sum','--check','SOURCE_SHA256SUMS'],cwd=REPAIR,check=True,stdout=subprocess.DEVNULL)
 # Check only the two reports that will be superseded. Training/export/score IDs untouched.
 old={name:subprocess.check_output(['scontrol','show','job','-o',job],text=True,timeout=20) for name,job in [('continue','87349'),('wide','87366')]}
 assert all('JobState=PENDING ' in v for v in old.values()),'Old report already running/ended: audit before replacement'
 jobs={};write(REPAIR/'SUBMISSION_PROGRESS.json',jobs)
 for name,dep,oldjob in [('continue','87348','87349'),('wide','87365','87366')]:
  jobs['report_'+name]=submit(REPAIR/('report_'+name+'.sbatch'),dep);write(REPAIR/'SUBMISSION_PROGRESS.json',jobs)
  subprocess.run(['scancel',oldjob],check=True)
 jobs['gain_gpu']=submit(REPAIR/'gain_gpu.sbatch');write(REPAIR/'SUBMISSION_PROGRESS.json',jobs)
 jobs['gain_report']=submit(REPAIR/'gain_report.sbatch',jobs['gain_gpu']);write(REPAIR/'SUBMISSION_PROGRESS.json',jobs)
 status=subprocess.check_output(['squeue','-j',','.join(jobs.values()),'-h','-o','%i|%j|%T|%P|%N|%b|%R'],text=True,timeout=30).splitlines()
 receipt=dict(time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),jobs=jobs,cancelled_only_pending_faulty_reports=['87349','87366'],unchanged_training=['87346','87363','87382','87386'],unchanged_export_and_score=['87347','87348','87364','87365'],baseline_report_repaired_on_CPU=True,reused_completed_full_regions=True,resources=dict(gain_gpu='1GPU/8CPU/96GiB;3090/4090/A6000;12h limit',gain_report='CPU;64GiB;6h limit',other_reports='CPU;64GiB;2h limit'),status='SUBMITTED_GPU_GATE_UNVERIFIED',single_scheduler_check=status,polling_stopped=True)
 write(REPAIR/'SUBMITTED.json',receipt);doc=ROOT/'docs/stage_a_repairs_20261124';write(doc/'SUBMITTED.json',receipt)
 with (doc/'HANDOFF.md').open('a') as f:f.write('\n## 实际提交\n\n```json\n'+json.dumps(receipt,indent=2,ensure_ascii=False)+'\n```\n\nGPU严格门禁尚未验证；已停止轮询，等用户通知完成后再检查。\n')
 print(json.dumps(receipt,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
