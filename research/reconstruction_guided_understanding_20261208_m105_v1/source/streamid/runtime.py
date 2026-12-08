"""Load the same verified precompiled renderer used by the stable baseline."""
import hashlib,importlib.util,sys
from pathlib import Path

PIN=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/.cache/torch_extensions_backup/gsplat_cuda_partial_1406/gsplat_cuda.so')
SHA='82403af8b36fb4b64774afc7462ea6611896fcfe7a02785098bce9ff50d8d751'


def prepare_renderer():
    import torch
    if hashlib.sha256(PIN.read_bytes()).hexdigest()!=SHA:raise ValueError('Pinned renderer differs')
    if 'gsplat_cuda' not in sys.modules:
        spec=importlib.util.spec_from_file_location('gsplat_cuda',PIN)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        sys.modules['gsplat_cuda']=module
    if Path(sys.modules['gsplat_cuda'].__file__).resolve()!=PIN.resolve():raise ValueError('Unpinned renderer already loaded')
    import gsplat
    sys.modules['gsplat.csrc']=sys.modules['gsplat_cuda'];gsplat.csrc=sys.modules['gsplat_cuda']
    return dict(path=str(PIN),sha256=SHA)
