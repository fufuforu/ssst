"""Supplement the completed full-model gates with controlled decoder coverage."""
import json,os,traceback
from pathlib import Path
import torch
from streamid.config import Config
from history_contract import run_contract
ROOT=Path(__file__).resolve().parent

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=('B','C'),required=True);arm=p.parse_args().arm
    assert int(os.environ['WORLD_SIZE'])==8
    rank=int(os.environ['RANK']);torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.use_deterministic_algorithms(False);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    directory=ROOT/'contracts'/arm;directory.mkdir(parents=True,exist_ok=True)
    try:
        c=Config();c.epochs=1
        row=run_contract(c,arm,'cuda');row.update(rank=rank,world=8,gpu=torch.cuda.get_device_name(),epochs=1)
        tmp=directory/f'rank{rank}.tmp';tmp.write_text(json.dumps(row,indent=2)+'\n');tmp.replace(directory/f'rank{rank}.json')
        print(json.dumps(row))
    except Exception:
        (directory/f'FAILED_rank{rank}.json').write_text(json.dumps(dict(traceback=traceback.format_exc()),indent=2)+'\n');raise
if __name__=='__main__':main()
