from pathlib import Path
import sys,tempfile,types,json,errno,hashlib
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from scripts.paper_ablation_final_storage import save_final_checkpoint,audit_optimizer_local

def main():
 torch.set_num_threads(4)
 p=torch.nn.Parameter(torch.ones(8));optimizer=torch.optim.AdamW([dict(params=[p],family='reconstruction')])
 for i in range(3):optimizer.zero_grad();p.square().sum().backward();optimizer.step()
 fake=types.SimpleNamespace(optim=optimizer,param_groups=optimizer.param_groups)
 assert audit_optimizer_local(fake,3)['reconstruction_steps']==3
 try:audit_optimizer_local(fake,4)
 except AssertionError:pass
 else:raise AssertionError('Wrong optimizer step accepted')
 optimizer.state[p]['exp_avg'][0]=float('nan')
 try:audit_optimizer_local(fake,3)
 except AssertionError:pass
 else:raise AssertionError('Nonfinite Adam moment accepted')
 base=Path('/space/blocks/mawb_instok_baseline4_six_paper_ablations_4gpu_20261108_v3_storagefix/storage_tests');base.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=base) as td:
  root=Path(td);final=root/'arm/train/checkpoint_final_live.pt';link=root/'workspace/arm/train/checkpoint_final_live.pt'
  payload=dict(model={'weight':torch.arange(65536,dtype=torch.float32)},progress=dict(epoch=4,update_in_epoch=0,full_updates=4172),meta={'test':True})
  rec=save_final_checkpoint(payload,final,link)
  assert link.is_symlink() and link.resolve()==final.resolve()
  assert hashlib.sha256(final.read_bytes()).hexdigest()==rec['sha256']
  saved=torch.load(link,weights_only=False);assert torch.equal(saved['model']['weight'],payload['model']['weight'])
  assert not {'optimizer','ema'}&set(saved)
  try:save_final_checkpoint(payload,final,link)
  except AssertionError:pass
  else:raise AssertionError('Existing final overwritten')
  final2=root/'bad/train/checkpoint_final_live.pt';link2=root/'workspace/bad/train/checkpoint_final_live.pt'
  with patch('scripts.factorial_final_checkpoint.torch.save',side_effect=OSError(errno.ENOSPC,'simulated no space')):
   try:save_final_checkpoint(payload,final2,link2)
   except RuntimeError as error:
    assert 'free_bytes=' in str(error) and 'simulated no space' in str(error)
   else:raise AssertionError('Write failure accepted')
  assert not final2.exists() and not link2.exists() and not list(final2.parent.glob('*.partial'))
 print('PASSED local Adam audit finite/step guards;actual blocks write+fsync+full readback+SHA+symlink;overwrite rejection;ENOSPC leaves no published model/link')
if __name__=='__main__':main()
