from pathlib import Path
import csv,json,hashlib,os
ROOT=Path(os.environ.get('STAGE_GAIN_REPO',Path(__file__).resolve().parents[1]))
RUN=Path(os.environ.get('STAGE_GAIN_RUN',ROOT/'experiments/stage_a_token_gain_mechanisms_20261124_v1'))
STAGE=ROOT/'experiments/stage_a_20261123_v1'
LOCAL=STAGE/'local_counterfactual_v3_stable_alpha'
DENSE=ROOT/'experiments/stage_a2_structural_20261123_v1/controls_v1/gpu'
RECOVER=ROOT/'experiments/stage_a_export_recovery_20261124_v1'
A0=ROOT/'experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2'
SPECS={'A0':dict(tokens=1024,children=64,root=A0,config=A0/'configuration.json',evaluation=A0/'siu3r/evaluation',scores=ROOT/'docs/superpoint_token_reconstruction_20261121/PER_VIEW_RESULTS.csv',checkpoint=A0/'train/checkpoint_final_live.pt',sha256='f9c83556bf9e8e33c832b79b2efeba6e942dd4fda8f3807861464a3bb0bf4f89'),
       'A1':dict(tokens=2048,children=32,root=STAGE/'A1',config=STAGE/'A1/B1/configuration.json',evaluation=RECOVER/'A1/B1/siu3r/evaluation',scores=RECOVER/'A1/reports/PER_VIEW_RESULTS.csv',checkpoint=STAGE/'A1/B1/train/checkpoint_final_live.pt',sha256='9f77e7c2d50befcdc0f07d8a26e3b3629ab475bf2818ab802aef2fd06940b99a'),
       'A2':dict(tokens=4096,children=16,root=STAGE/'A2',config=STAGE/'A2/B1/configuration.json',evaluation=RECOVER/'A2/B1/siu3r/evaluation',scores=RECOVER/'A2/reports/PER_VIEW_RESULTS.csv',checkpoint=STAGE/'A2/B1/train/checkpoint_final_live.pt',sha256='2eb83d98a12779bd763a99d632043f92f09c1d79c929cd8ad7211b90aba530fe')}
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
    with Path(p).open('w') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
def csvread(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
