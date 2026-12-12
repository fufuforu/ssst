"""Strict numeric JSON output; never affects inference or metric computation."""
import json
from pathlib import Path
import numpy as np
import torch

def numeric_default(value):
    if torch.is_tensor(value):return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError('Unsupported report object: '+type(value).__name__)

def write_json(path,value):
    # Validate before touching the destination. Keep NaN/Infinity errors visible.
    encoded=json.dumps(value,indent=2,allow_nan=False,default=numeric_default)+'\n'
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(encoded);temporary.replace(path)
