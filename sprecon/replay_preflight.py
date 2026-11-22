"""Validate sealed replay references before any data staging or GPU model loading."""
from pathlib import Path
import argparse,ast,hashlib,json


def embedded_identity(text):
    messages=[node for node in ast.walk(ast.parse(text)) if isinstance(node,ast.Assert) and isinstance(node.msg,ast.Constant) and node.msg.value=='Replay initialization differs from failed run']
    assert len(messages)==1,'Expected exactly one replay identity assertion'
    paths=[node.args[0].value for node in ast.walk(messages[0]) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='Path' and len(node.args)==1 and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str)]
    assert len(paths)==1
    path=Path(paths[0]);assert path.is_absolute(),'Replay identity must be an absolute path'
    return path


def verify(trainer,configuration):
    cfg=json.loads(Path(configuration).read_text());identity=embedded_identity(Path(trainer).read_text())
    payload=identity.read_bytes();data=json.loads(payload)
    assert len(data['common_trainable_parameter_sha256'])==64
    assert cfg['epochs']==4 and cfg['updates']==4172 and cfg['global_batch']==8
    source=Path(cfg['replay_source']);assert source.is_absolute() and source.is_dir()
    for rank in range(8):
        assert (source/f'updates_rank{rank:02d}.jsonl').is_file()
        assert (source/f'GRADIENT_FAILURE_119_rank{rank:02d}.json').is_file()
    assert Path(cfg['source_checkpoint']).is_absolute() and Path(cfg['source_checkpoint']).is_file()
    return dict(status='PASSED',identity_path=str(identity),identity_file_sha256=hashlib.sha256(payload).hexdigest(),
        all_rank_replay_inputs_present=True,epochs=4,updates=4172,global_batch=8)


def main():
    p=argparse.ArgumentParser();p.add_argument('--trainer',required=True);p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=verify(a.trainer,a.config);Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
