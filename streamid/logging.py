"""Do not log invented zeroes for metrics that have not actually been measured."""
import json
from pathlib import Path

SCALARS=('rec/context_psnr rec/novel_psnr rec/context_ssim rec/novel_ssim '
    'rec/context_lpips rec/novel_lpips rec/depth_absrel rec/depth_rmse '
    'und/context_miou und/novel_miou und/context_pq und/novel_pq und/context_ap50 und/novel_ap50 '
    'loss/total loss/reconstruction loss/classification loss/mask_bce loss/mask_dice loss/id_prediction '
    'id/existing_id_accuracy id/new_id_accuracy id/overall_accuracy id/id_switches '
    'id/num_active_global_ids id/num_new_instances id/num_valid_object_queries '
    'memory/num_reconstruction_tokens memory/num_gaussians memory/num_historical_object_tokens '
    'memory/kv_cache_size runtime/peak_gpu_memory runtime/train_step_time runtime/inference_frame_time').split()


class Logger:
    def __init__(self,directory):
        from torch.utils.tensorboard import SummaryWriter
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        self.writer=SummaryWriter(str(directory/'tensorboard'),flush_secs=15)
        self.file=(directory/'metrics.jsonl').open('a')

    def add(self,step,values):
        for key,value in values.items():
            if value is not None: self.writer.add_scalar(key,float(value),step)
        self.file.write(json.dumps(dict(step=step,**values))+'\n');self.file.flush()

    def close(self):
        self.writer.close();self.file.close()

    def add_saved_images(self,step,directory,prefix):
        import numpy as np
        from PIL import Image
        directory=Path(directory)
        for frame in (0,4):
            for kind in ('rgb','depth','semantic','instance','panoptic'):
                path=directory/f'{frame:02d}_{kind}.png'
                if path.is_file():
                    with Image.open(path) as image:value=np.asarray(image.convert('RGB')).copy()
                    self.writer.add_image(f'visual/{prefix}/frame{frame}/{kind}',value,step,dataformats='HWC')


def identity_accuracy(logits,targets,valid,new_word):
    correct=logits.argmax(-1)==targets
    def accuracy(mask): return float(correct[mask].float().mean()) if mask.any() else None
    return {'id/existing_id_accuracy':accuracy(valid&(targets!=new_word)),
        'id/new_id_accuracy':accuracy(valid&(targets==new_word)),'id/overall_accuracy':accuracy(valid)}
