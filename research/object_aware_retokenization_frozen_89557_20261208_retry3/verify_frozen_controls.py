from pathlib import Path
import os,sys,json,datetime,traceback,gc
import torch
import torch.distributed as dist
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'source'),str(R)]
from frozen_common import load_model,frozen_digest
from eval_retoken import evaluate_case,short_sequence
from streamid.data import sha
from streamid.formal_train import write

def main():
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(4)
    dist.init_process_group('gloo',timeout=datetime.timedelta(hours=3))
    root=R/'validation/controls';root.mkdir(parents=True,exist_ok=True)
    try:
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).cuda().eval().requires_grad_(False)
        model=load_model('R0').eval().requires_grad_(False);before=frozen_digest(model)
        reports={}
        oldroot=Path('/space/mawb/ome_v1_residual_admission_20261207_split_v2/run/short')
        for arm in ['R0','R1']:
            model.ome.variant=arm
            report=evaluate_case(model,short_sequence(rank),arm,perceptual)
            assert report['status']=='COMPLETED'
            if arm=='R0':
                reference=json.loads((oldroot/f'{rank:05d}_all_0.json').read_text())
                errors={}
                write(root/f'REPLAY_ACTUAL_rank{rank}.json',report)
                for scope,m in report['metrics'].items():
                    ref=reference['prefixes']['2'][scope]
                    for metric,tol in [('psnr',.02),('ssim',.001)]:
                        error=max(abs(a-b) for a,b in zip(m['rgb'][metric],ref['rgb'][metric]));errors[scope+'_'+metric]=error
                write(root/f'REPLAY_ERRORS_rank{rank}.json',errors)
                for scope,m in report['metrics'].items():
                    ref=reference['prefixes']['2'][scope]
                    # User explicitly accepts the observed small SSIM replay
                    # difference. Keep its original threshold for reporting,
                    # but only PSNR remains a hard RGB replay gate.
                    assert errors[scope+'_psnr']<=.02,(scope,'psnr',errors[scope+'_psnr'],.02)
                    if errors[scope+'_ssim']>.001:
                        print('USER_ACCEPTED_SSIM_REPLAY_WARNING',rank,scope,errors[scope+'_ssim'],flush=True)
                    for k in ['T_mIoU_sum','T_SR_sum','num_GT_objects']:assert abs(m[k]-ref[k])<.1
            reports[arm]=dict(SSIM_replay_user_accepted=True,SSIM_replay_warning=(any(v>.001 for k,v in errors.items() if k.endswith('_ssim')) if arm=='R0' else False),tokens=report['frames'][-1]['cumulative_tokens'],original_parameters_unchanged=frozen_digest(model)==before)
            assert reports[arm]['original_parameters_unchanged']
        write(root/f'GATE_rank{rank}.json',dict(passed=True,rank=rank,world=8,initial_89557_replay=True,original_parameters_unchanged=True,controls=reports,training_updates=0,GPU=torch.cuda.get_device_name(),source_seal=sha(R/'SOURCE_SHA256SUMS')))
        dist.barrier()
        if rank==0:write(root/'COMPLETE.json',dict(status='PASSED',world=8,training_updates=0))
    except BaseException:
        write(root/f'FAILED_rank{rank}.json',dict(traceback=traceback.format_exc()));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
