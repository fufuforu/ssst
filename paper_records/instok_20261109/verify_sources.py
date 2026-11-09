"""Verify published executed source bytes or restore the source subset of a variant.

No CUDA, PyTorch, dataset or checkpoint is needed. Binary runtime dependencies
are deliberately declared, not bundled. Run with Python3 and skip Git LFS smudge
when cloning to preserve any inherited upstream pointer files.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--variant');p.add_argument('--destination',type=Path);a=p.parse_args();index=json.loads((HERE/'SOURCE_INDEX.json').read_text());names=[a.variant] if a.variant else list(index['variants'])
 if a.destination:assert a.variant and not a.destination.exists();a.destination.mkdir(parents=True)
 for name in names:
  r=json.loads((ROOT/index['variants'][name]['source_manifest']).read_text())
  for rel,expected in r['files'].items():
   source=HERE/'variants'/name/'source_overrides'/rel
   if not source.is_file():source=ROOT/rel
   data=source.read_bytes();assert hashlib.sha256(data).hexdigest()==expected,(name,rel)
   if a.destination:
    dest=a.destination/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);dest.chmod(0o755 if r['modes'][rel]=='100755' else 0o644)
  print(name,r['execution_commit'],len(r['files']),'source files VERIFIED;',len(r['omitted_dependencies']),'binary/asset dependencies declared')
if __name__=='__main__':main()
