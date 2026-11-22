"""Exercise torchrun's actual parser without starting GPU workers."""
from pathlib import Path
import shlex
import pytest
from torch.distributed.run import get_args_parser


@pytest.mark.parametrize('module,target_args',[
    ('sprecon.evaluate',['--run','/tmp/reconstruction','--arm','B0']),
    ('sprecon.train',['--run-root','/tmp/reconstruction/B1','--smoke']),
    ('sprecon.train',['--run-root','/tmp/reconstruction/B2']),
])
def test_explicit_torchrun_script_boundary(module,target_args):
    parsed=get_args_parser().parse_args(['--standalone','--nproc_per_node=4','-m','--',module,*target_args])
    assert parsed.module and parsed.training_script==module
    assert parsed.training_script_args==target_args


def test_sealed_recovery_dispatch_uses_valid_argument_boundary():
    root=Path(__file__).resolve().parents[1]/'experiments/superpoint_token_reconstruction_20261121_v1/parallel_dispatch_v2'
    count=0
    for role in ('B0','B1','B2'):
        for line in (root/f'{role}.sh').read_text().splitlines():
            command=shlex.split(line)
            if 'torch.distributed.run' not in command:continue
            args=command[command.index('torch.distributed.run')+1:]
            parsed=get_args_parser().parse_args(args)
            assert parsed.module and parsed.training_script in ('sprecon.evaluate','sprecon.train')
            assert parsed.training_script_args[0] in ('--run','--run-root')
            count+=1
    assert count==7
