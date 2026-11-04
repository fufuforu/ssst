"""Verify exact executed source variants; optionally restore one to a new folder.

Clone using GIT_LFS_SKIP_SMUDGE=1 to retain original historical asset pointers.
No checkpoints, data, CUDA, or cluster access is required.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--variant');p.add_argument('--destination',type=Path);a=p.parse_args()
 index=json.loads((HERE/'SOURCE_INDEX.json').read_text());names=[a.variant] if a.variant else list(index['runs'])
 if a.destination:
  assert a.variant,'Choose one --variant when restoring';assert not a.destination.exists(),'Destination must be new'
  a.destination.mkdir(parents=True)
 for name in names:
  record=json.loads((HERE/name/'SOURCE_IDENTITY.json').read_text())
  for rel,h in record['files'].items():
   source=HERE/name/'source_overrides'/rel
   if not source.exists():
    source=HERE/"source_base"/rel
    if not source.exists():source=ROOT/rel
   assert digest(source)==h,(name,rel,'source differs')
   if a.destination:
    target=a.destination/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target);shutil.copymode(source,target)
    assert digest(target)==h
  print(name,record['execution_commit'],len(record['files']),'files: VERIFIED')
if __name__=='__main__':main()
