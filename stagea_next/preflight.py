"""CPU checkpoint identity/data-order checks; never substitutes for a GPU smoke."""
from pathlib import Path
import json,torch
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'experiments/stage_a2_next_20261124_v1'
def main():
 proofs={}
 for name in ['continue256_epoch8','anchor1024_fresh4']:
  cfg=json.loads((DEST/name/'B1/configuration.json').read_text());saved=torch.load(cfg['source_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
  assert saved['progress']==dict(epoch=cfg['source_epochs'],update_in_epoch=0,full_updates=cfg['source_updates'])
  assert saved['meta']['manifest_sha256']==cfg['manifest_sha256'] and saved['meta']['heldout_sha256']==cfg['heldout_sha256']
  if cfg['continuation']:
   assert saved['model']['core.reconstruction.gs_tokens'].shape==(4096,2048)
   assert saved['model']['core.reconstruction.post_rgb_gs_tokens'].shape==(4096,2048)
   assert saved['meta']['required_budget_native_options']==dict(num_gs_tokens=4096,num_gaussians_per_token=16)
  else:assert not saved['optimizer']['state']
  proofs[name]=dict(source_progress=saved['progress'],task_tensor_count=len(saved['model']),source_metadata_validated=True,trained_decoder_transfer=cfg['continuation'],new_optimizer=True,note='CPU source validation only; exact destination copy and full forward/backward verified in GPU smoke')
  del saved
 # Exercise the actual pinned torch permutation and all4172 global batches.
 import ast
 code=ROOT/'experiments/stage_a_20261123_v1/A2/model_code/scripts/dual_stream_training_policy.py'
 tree=ast.parse(code.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='epoch_order');ns={'torch':torch}
 assignments=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('RECIPE','CONFIG') for t in n.targets)]
 exec(compile(ast.Module(body=assignments+[fn],type_ignores=[]),'original_epoch_order','exec'),ns)
 for name in proofs:
  cfg=json.loads((DEST/name/'B1/configuration.json').read_text());epochs=list(range(cfg['source_epochs'],cfg['source_epochs']+4));orders=[ns['epoch_order'](8337,e) for e in epochs]
  assert all(len(v)==8344 for v in orders)
  # Rank-batch arithmetic uses the unchanged8GPU globalbatch8 production loop.
  assert sum(len(order)//8 for order in orders)==4172
  proofs[name]['data_epochs']=epochs;proofs[name]['global_batches']=4172;proofs[name]['all_epoch_order_lengths']=list(map(len,orders))
 (DEST/'CPU_PREFLIGHT.json').write_text(json.dumps(dict(status='PASSED',arms=proofs,gpu_smoke='PENDING'),indent=2)+'\n')
 print(json.dumps(proofs,indent=2))
if __name__=='__main__':main()
