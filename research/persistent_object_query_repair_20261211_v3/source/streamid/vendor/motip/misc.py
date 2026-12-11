# Helpers extracted from MCG-NJU/MOTIP models/misc.py (Apache-2.0).
import copy
import torch
from torch import nn


def _get_clones(module, n):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


def label_to_one_hot(labels, n_classes, dtype=torch.float32):
    return torch.eye(n=n_classes, device=labels.device, dtype=dtype)[labels]
