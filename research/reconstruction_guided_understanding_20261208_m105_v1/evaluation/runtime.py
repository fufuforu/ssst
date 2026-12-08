import os,sys
from pathlib import Path
R=Path(__file__).resolve().parent;E=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb/streamvggt_2view_adapt_a2sam2048_20261202_v1/runtime/environment')
args=sys.argv[1:]
if args and args[0]=='--':args=args[1:]
assert args
for p in [R/'runtime/tmp',R/'runtime/cache']:p.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PYTHONHOME=str(E),LD_LIBRARY_PATH=str(E/'lib'),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONSAFEPATH='1')
env['PYTHONPATH']=':'.join(map(str,[R/'source',E/'lib/python3.11',E/'lib/python3.11/lib-dynload',E/'lib/python3.11/site-packages']))
for key in ('TMPDIR','TMP','TEMP'):env[key]=env.get(key,str(R/'runtime/tmp'))
env['XDG_CACHE_HOME']=env.get('XDG_CACHE_HOME',str(R/'runtime/cache'))
for key,leaf in [('TORCH_EXTENSIONS_DIR','torch_extensions'),('CUDA_CACHE_PATH','cuda'),('TRITON_CACHE_DIR','triton'),('MPLCONFIGDIR','mpl'),('TORCH_HOME','torch')]:
 env[key]=env.get(key,str(R/'runtime/cache'/leaf))
allowed=Path('/space0/mawb/reconstruction_guided_understanding_20261208_m105_v1/assets/space/mawb').resolve()
for key in ('TMPDIR','TMP','TEMP','XDG_CACHE_HOME','TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH','TRITON_CACHE_DIR','MPLCONFIGDIR','TORCH_HOME'):
 assert os.path.commonpath([str(Path(env[key]).resolve()),str(allowed)])==str(allowed)
 Path(env[key]).mkdir(parents=True,exist_ok=True)
python=str(E/'bin/python');os.execve(python,[python]+args,env)
