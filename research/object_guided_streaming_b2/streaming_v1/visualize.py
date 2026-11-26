# SPDX-License-Identifier: Apache-2.0
import numpy as np
from PIL import Image


def label_colors(labels):
    values=np.asarray(labels,dtype=np.int64)
    # Stable pure-ID hashing: the same persistent instance ID keeps its color.
    return np.stack(((values*37+17)%251,(values*73+31)%253,(values*109+47)%255),-1).astype(np.uint8)


def save_maps(folder,prefix,rgb,depth,semantic,instance,panoptic):
    folder.mkdir(parents=True,exist_ok=True)
    Image.fromarray((rgb.clip(0,1)*255).astype(np.uint8)).save(folder/(prefix+'_rgb.png'))
    valid=depth[np.isfinite(depth)&(depth>0)]
    high=float(np.quantile(valid,.95)) if len(valid) else 1.
    value=np.nan_to_num(depth/high,nan=0,posinf=0).clip(0,1)
    Image.fromarray((value*65535).astype(np.uint16)).save(folder/(prefix+'_depth.png'))
    Image.fromarray(label_colors(semantic+1)).save(folder/(prefix+'_semantic.png'))
    colors=label_colors(instance);colors[instance==0]=0
    Image.fromarray(colors).save(folder/(prefix+'_instance.png'))
    Image.fromarray(label_colors(panoptic)).save(folder/(prefix+'_panoptic.png'))
