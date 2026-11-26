# SPDX-License-Identifier: Apache-2.0
"""Keep exactly the same global batches for 8x1 or 4x2 hardware layouts."""
import math
import torch
from torch.utils.data import Sampler


class GlobalBatchSampler(Sampler):
    def __init__(self,dataset,world,rank,accumulation,seed=42):
        if not len(dataset) or world<1 or accumulation<1 or not 0<=rank<world:raise ValueError('Invalid sampler configuration')
        self.size=len(dataset);self.world=world;self.rank=rank;self.accumulation=accumulation
        self.seed=seed;self.epoch=0
        self.total=math.ceil(self.size/(world*accumulation))*world*accumulation
    def set_epoch(self,epoch):self.epoch=epoch
    def __len__(self):return self.total//self.world
    def __iter__(self):
        order=torch.randperm(self.size,generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist()
        order=(order*((self.total+len(order)-1)//len(order)))[:self.total]
        return iter(order[self.rank:self.total:self.world])
