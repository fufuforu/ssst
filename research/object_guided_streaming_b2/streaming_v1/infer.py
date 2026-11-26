# SPDX-License-Identifier: Apache-2.0
import argparse,json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .config import Config
from .factory import build_a2,SHA


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--frames',required=True,nargs='+');p.add_argument('--intrinsics',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--state',type=Path)
    a=p.parse_args();saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    if saved['baseline_sha256']!=SHA:raise ValueError('Checkpoint identity mismatch')
    model=build_a2(Config(**saved['config']));model.load_state_dict(saved['model'],strict=True);model.eval()
    del saved
    from .state import SceneState
    state=SceneState.load(a.state,'cuda') if a.state else model.init_state()
    raw=np.loadtxt(a.intrinsics).astype(np.float32)
    k=torch.tensor([raw[0,0],raw[1,1],raw[0,2],raw[1,2]],device='cuda')[None]
    a.output.mkdir(parents=True,exist_ok=False)
    with torch.no_grad():
        for t,path in enumerate(a.frames):
            with Image.open(path) as im:rgb=np.asarray(im.convert('RGB')).copy()
            if rgb.shape!=(256,256,3):raise ValueError('Provide processed256 RGB and matching K; no silent crop')
            image=torch.from_numpy(rgb).permute(2,0,1).float()[None].cuda()/255
            with torch.autocast('cuda',dtype=torch.bfloat16):pred,state=model.step(image,k,state)
            # Single output snapshot is debug artifact, never fed into model.
            render=model.render(pred,pred['c2w'][:,None],k[:,None])
            torch.save({name:value.cpu() for name,value in pred.items() if torch.is_tensor(value)},a.output/f'step{t+1:02d}.pt')
            Image.fromarray((render['images_pred'][0,0].clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)).save(a.output/f'rgb{t+1:02d}.png')
        state.save(a.output/'scene_state.pt')
    (a.output/'COMPLETE.json').write_text(json.dumps(dict(status='PASSED',frames=len(a.frames),tokens=state.spatial.latent_tokens.shape[1])))


if __name__=='__main__':main()
