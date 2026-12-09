"""Explicit allowlist publication; never copy weights/data/environment/secrets."""
from pathlib import Path
import os,subprocess,json,argparse,shutil,gzip,hashlib,datetime
R=Path(__file__).resolve().parent
REPO='https://github.com/fufuforu/ssst.git'
BRANCH='research/object-aware-retokenization-frozen-89557-20261207'
CHECKOUT=R/'publication/repo';REL='research/object_aware_retokenization_frozen_89557_20261208_retry3'
ENV=dict(os.environ,GIT_TERMINAL_PROMPT='0',https_proxy='http://127.0.0.1:17892',http_proxy='http://127.0.0.1:17892')
def git(*args,check=True):
    p=subprocess.run(['git','-C',str(CHECKOUT),*args],env=ENV,capture_output=True,text=True,timeout=240)
    if check and p.returncode:raise RuntimeError('git '+args[0]+': '+p.stderr[-1500:])
    return p
def candidates(results):
    files=list((R/'source').rglob('*'))
    files += list(R.glob('*.py'))+list(R.glob('*.sbatch'))+list(R.glob('*.md'))
    files += [R/n for n in ['OFFICIAL_WEIGHTS.json','BASE_SOURCE.json','DATA_PROTOCOL.json','LOCAL_PERCEPTUAL_WEIGHTS.json','SOURCE_SHA256SUMS','SUBMISSION.json','PROTOCOL.json','SCOPE_CHANGE.json','REPLAY_FIX.json','DETERMINISM_FIX.json']]
    files += list((R/'validation').rglob('*.json'))
    files += [R/'literature/REVIEW_ZH.md',R/'literature/SOURCES.json']
    files += list((R/'reference').glob('*.json'))
    if results:
        files+=list((R/'results').glob('*'))
        files+=list((R/'run').glob('*/COMPLETE.json'))+list((R/'run').glob('*/STARTED.json'))
        files+=list((R/'evaluation').glob('*/COMPLETE_rank*.json'))
        files+=list((R/'run').glob('*/metrics.jsonl'))
    return sorted(set(p for p in files if p.is_file() and not p.is_symlink() and p.suffix.lower() in ['.py','.sbatch','.md','.json','.txt','.png','.jsonl',''] and '__pycache__' not in p.parts))
def main():
    p=argparse.ArgumentParser();p.add_argument('--results',action='store_true');a=p.parse_args()
    record=dict(repository='fufuforu/ssst',branch=BRANCH,path=REL,results_requested=a.results,time=datetime.datetime.now().astimezone().isoformat())
    try:
        if not (CHECKOUT/'.git').exists():
            CHECKOUT.mkdir(parents=True,exist_ok=True)
            # Sparse checkout in our own experiment; other worktrees untouched.
            git('init');git('remote','add','origin',REPO)
            git('config','credential.helper','cache --timeout=86400')
            git('config','user.name','mawb');git('config','user.email','mawb@users.noreply.github.com')
        if git('rev-parse','--verify','retoken-base',check=False).returncode:
            # Cluster Git predates the sparse-checkout porcelain and needs the
            # partial-clone extension before a filtered fetch.
            git('config','core.repositoryformatversion','1')
            git('config','extensions.partialClone','origin')
            git('config','remote.origin.promisor','true')
            git('config','remote.origin.partialclonefilter','blob:none')
            git('fetch','--depth=1','--filter=blob:none','origin','research/ome-v1-residual-admission-20261207')
            git('config','core.sparseCheckout','true')
            (CHECKOUT/'.git/info/sparse-checkout').write_text('/README.md\n/'+REL+'/\n')
            if git('show-ref','--verify','refs/heads/'+BRANCH,check=False).returncode:
                git('checkout','-b',BRANCH,'FETCH_HEAD')
            else:git('checkout',BRANCH)
            git('tag','retoken-base','FETCH_HEAD')
        target=CHECKOUT/REL;target.mkdir(parents=True,exist_ok=True)
        entries=[]
        for src in candidates(a.results):
            rel=src.relative_to(R);dst=target/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            if src.suffix=='.jsonl':
                dst=dst.with_suffix(dst.suffix+'.gz')
                with src.open('rb') as f,gzip.open(dst,'wb') as out:shutil.copyfileobj(f,out)
            else:shutil.copy2(src,dst)
            entries.append(dict(path=str(dst.relative_to(CHECKOUT)),sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),bytes=dst.stat().st_size))
        (R/'publication/ENTRIES.json').write_text(json.dumps(entries,indent=2)+'\n')
        git('add','--',REL)
        if git('diff','--cached','--quiet',check=False).returncode:
            git('commit','-m','Object-aware retokenization: '+('short-window results and analysis' if a.results else 'isolated implementation, protocol and validation'))
        record['local_commit']=git('rev-parse','HEAD').stdout.strip()
        bundle=R/'publication/object_aware_retokenization.bundle'
        git('bundle','create',str(bundle),BRANCH,'^retoken-base')
        pushed=git('push','origin','HEAD:refs/heads/'+BRANCH,check=False)
        record['published']=pushed.returncode==0
        if pushed.returncode:record['error']=pushed.stderr[-1500:]
        else:record['url']='https://github.com/fufuforu/ssst/tree/'+BRANCH+'/'+REL
        record['bundle']=str(bundle)
    except Exception as e:
        record.update(published=False,error=str(e))
    (R/'PUBLISH.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
    # Publication failure does not invalidate completed scientific results.
if __name__=='__main__':main()
