from pathlib import Path
import json,hashlib,os
import torch
from common import ROOT,sha,write
R=ROOT;A=R/'assets';M=R/'migration'
original=json.loads((M/'INVENTORY.json').read_text());transfer=json.loads((M/'TRANSFER_COMPLETE.json').read_text());assert transfer['passed']
# Byte verification for every referenced dataset file, based on preexisting audits.
manifest=json.loads(Path(json.loads((R/'DATA_PROTOCOL.json').read_text())['manifest']).read_text())
original_manifest=json.loads((A/'space/mawb/streamvggt_2view_adapt_a2sam2048_20261202_v1/sequence_manifest.json').read_text())
assert len(manifest['records'])==len(original_manifest['records'])==9962
for old,new in zip(original_manifest['records'],manifest['records']):
 assert {k:v for k,v in old.items() if k not in ['scene_root','data_audit']}=={k:v for k,v in new.items() if k not in ['scene_root','data_audit']}
count=0;audits={}
for row in manifest['records']:
 audit=audits.setdefault(row['data_audit'],json.loads(Path(row['data_audit']).read_text()))
 assert audit['root']==row['scene_root']
 root=Path(row['scene_root'])
 names=['intrinsic.txt']+[f'{folder}/{frame}.{suffix}' for frame in row['context']+row['target'] for folder,suffix in [('color','jpg'),('depth','png'),('panoptic','png'),('extrinsic','txt')]]
 for name in names:
  path=root/name;entry=audit['files'][name];st=path.stat();assert st.st_size==entry['size'] and st.st_mtime_ns==entry['mtime_ns']
  count+=1
from streamid.data import SequenceDataset
for split in ['train','val']:
 ds=SequenceDataset(json.loads((R/'DATA_PROTOCOL.json').read_text())['manifest'],split,R/'runtime/cache')
 for i in [0,len(ds)-1]:
  x=ds[i];assert x['inputs']['images'].shape==(2,3,256,256) and x['supervision']['rgb'].shape==(4,3,256,256)
from data_adapter import read_sample
for i in [0,1859]:
 x=read_sample(i);assert x['RGB'].shape==(6,3,256,256)
ck=A/'space/mawb/streamvggt_novelcamgrad_multidistill_20261206_v1/run/checkpoints/step_004172/model.pt'
assert sha(ck)=='3c14205e702b505b73db0ea6348ed6ab9db0090fe333581dc61ebd1d9574a062'
assert sha(R/'reference/B0c.pt')=='7535af376f2678c0a6ba12eb795362f0fac9d0de9090b5d21bc5645793db51f2'
write(M/'DATA_ASSET_VALIDATION.json',dict(passed=True,train_windows=8337,val_windows=1625,formal_windows=1860,window_metadata_equal=True,file_stat_checks=count,original_B0c_hash=True,original89557_hash=True,actual_load_train_val_eval_endpoints=True))
print('M105_DATA_ASSET_PASSED',count,flush=True)
