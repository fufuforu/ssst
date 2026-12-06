"""Fail closed before formal training; create the real-GPU recipe report."""
from pathlib import Path
import argparse,hashlib,json,math,sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
from streamid.config import Config

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--gate',default='preflight');args=parser.parse_args();G=R/args.gate
 config=Config().to_dict();start=json.loads((G/'STARTED.json').read_text());done=json.loads((G/'COMPLETE.json').read_text())
 assert done['status']=='PASSED' and done['updates']==3 and done['world']==8 and done['a2_dynamic_queries']
 assert done['checkpoint_roundtrip_verified'] and done['rgb_gradients_checked'] and done['ome_gpu_verified']
 assert config['training_camera_protocol']==config['evaluation_camera_protocol']=='anysplat_style_existing_causal_student'
 assert not config['auxiliary_training_camera_gradients'] and config['context_frontend']=='sequential_full_BPTT'
 assert start['config']==config and start['source_seal_sha256']==sha(R/'SOURCE_SHA256SUMS')
 assert not config['render_depth_detach'] and not config['render_depth_normalize_by_mean'] and not config['render_depth_use_alpha_mask']
 assert config['render_depth_weight']==.1 and config['render_depth_keep_fraction']==.3 and 'history_context_weight' not in config
 assert json.loads((R/'RECIPE_CPU_VALIDATION.json').read_text())['passed']
 assert json.loads((R/'PREDCAM_CPU_VALIDATION.json').read_text())['passed']
 assert json.loads((R/'PREFLIGHT_LPIPS_CPU_VALIDATION.json').read_text())['passed']
 results=[]
 for rank in range(8):
  for file in ['TRAIN_EVAL_CAMERAS','OME_CONTRACT','CHECKPOINT_ROUNDTRIP','EXPLICIT_ID_UPDATE','CACHE_CONSISTENCY','DUAL_MODE_EVAL']:
   assert json.loads((G/f'{file}_rank{rank}.json').read_text())['passed'],(file,rank)
  for step in [1,2,3]:
   x=json.loads((G/f'GPU_STEP_{step}_rank{rank}.json').read_text());m=x['metrics'];assert x['passed'] and x['teacher_gradients_absent']
   assert m['camera/GT_camera_used']==0 and m['camera/predicted_target_RGB_camera_only']==1 and m['camera/repeated_Context_consistent']==1 and m['camera/render_only_scale']==1
   assert m['supervision/RGB_pairs']==5 and m['supervision/depth_pairs']==3 and m['supervision/global_context_mask_pairs']==2
   assert m['supervision/depth_selected_coverage']==1 and m['supervision/depth_selected_pixels']>0
   assert m['loss/render_depth_context']>=0 and m['grad/reconstruction']>0 and m['grad/objects']>0 and m['grad/backbone']>0
   assert 0<x['peak_bytes']<x['device_total_memory']
   assert all(not isinstance(v,(float,int)) or math.isfinite(v) for v in m.values())
   if step in [1,3]:
    assert m['audit/understanding_reconstruction_gradient_absent']==1 and m['audit/extra_understanding_gradient_absent']==1
    assert m['audit/depth_reference_grad_L2']>0 and m['audit/depth_MSE_weighted_geometry_head_grad_L2']>0
    assert m['audit/render_depth_reconstruction_gradient_L1']>0 and m['audit/history_context_reconstruction_gradient_L1']>0
   if step==3:assert m['recipe/lpips_weight']>0
   results.append(dict(rank=rank,step=step,GPU=x['gpu'],peak_allocated_bytes=x['peak_bytes'],peak_reserved_bytes=m['runtime/peak_reserved_gpu_memory'],depth_MSE=m['loss/render_depth_context'],weighted_depth_loss=.1*m['loss/render_depth_context'],rgb_L1=m['loss/rgb_l1'],gradient_metrics={k:v for k,v in m.items() if k.startswith(('audit/','clip/','grad/'))},mean_queries=m['understanding/object_queries'],weighted_depth_to_RGB_loss_ratio=.1*m['loss/render_depth_context']/max(m['loss/rgb_l1'],1e-12),weighted_depth_to_RGB_geometry_head_grad_ratio=m['audit/depth_MSE_weighted_geometry_head_grad_L2']/max(m['audit/RGB_L1_geometry_head_grad_L2'],1e-12) if 'audit/RGB_L1_geometry_head_grad_L2' in m else None))
  diag=json.loads((G/f'DUAL_MODE_EVAL_rank{rank}.json').read_text())['diagnostics'];assert diag['camera_scale']==1 and diag['camera_repeated_Context_consistent']==1
  assert json.loads((G/f'DUAL_MODE_EVAL_rank{rank}.json').read_text())['GT_aligned_entry_verified']
  assert diag['camera_GT_used']==0 and diag['camera_scene_unchanged']==1
 summary=dict(passed=True,source_seal_sha256=sha(R/'SOURCE_SHA256SUMS'),config=config,world=8,real_GPU=True,checks='A2 dynamic query,5RGB/3Depth/2GlobalMask pairs,mask isolation,reference gradient,LPIPS stage,cache and predicted+GT camera entries,OME and checkpoint roundtrip',rows=results,peak_allocated_GiB=max(x['peak_allocated_bytes'] for x in results)/2**30,peak_reserved_GiB=max(x['peak_reserved_bytes'] for x in results)/2**30)
 lines=['# GPU preflight验收：通过','', '静态逐项依据见训练目录RECIPE_COMPARISON_ZH.md。此报告在正式训练启动前生成。','',f"8×{results[0]['GPU']}；3步，覆盖LPIPS开启阶段。峰值allocated {summary['peak_allocated_GiB']:.3f} GiB；reserved {summary['peak_reserved_GiB']:.3f} GiB。",'', '|rank|step|depth MSE|0.1×depth|RGB L1|weighted depth/RGB grad|peak GiB|','|---:|---:|---:|---:|---:|---:|---:|']
 for x in results:
  ratio=x['weighted_depth_to_RGB_geometry_head_grad_ratio'];ratio_text='未在该步测量' if ratio is None else format(ratio,'.7g')
  lines.append(f"|{x['rank']}|{x['step']}|{x['depth_MSE']:.7g}|{x['weighted_depth_loss']:.7g}|{x['rgb_L1']:.7g}|{ratio_text}|{x['peak_allocated_bytes']/2**30:.3f}|")
 lines+=['','实际梯度探针（geometry_head）原始/加权L2、reference-side梯度、两个分支clip前总范数及全部模块梯度见RECIPE_GPU_GATE.json。没有自动调整任何Loss权重或筛掉高Loss样本。']
 (G/'RECIPE_GPU_REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
 (G/'RECIPE_GPU_GATE.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=True,peak_allocated_GiB=summary['peak_allocated_GiB'],report=str(G/'RECIPE_GPU_REPORT_ZH.md')),indent=2))
if __name__=='__main__':main()
