"""Keep evaluation construction and cached-result reuse neutral to training RNG."""
from functools import wraps
import random
import numpy as np
import torch

def rng_neutral(function):
    @wraps(function)
    def run(*args,**kwargs):
        python=random.getstate();numpy=np.random.get_state();cpu=torch.get_rng_state()
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        try:return function(*args,**kwargs)
        finally:
            random.setstate(python);np.random.set_state(numpy);torch.set_rng_state(cpu)
            if cuda is not None:torch.cuda.set_rng_state(cuda)
    return run
