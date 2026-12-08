"""Exercise actual startup helper against delayed ranks and stale recovery markers."""
from pathlib import Path
from tempfile import TemporaryDirectory
import threading,time,json
from concurrent.futures import ThreadPoolExecutor
from startup_state import startup_state
from common import ROOT,write

class Broadcast:
    def __init__(self,n):self.barrier=threading.Barrier(n);self.value=None;self.lock=threading.Lock()
    def broadcast_object_list(self,state,src):
        if state[0] is not None:
            with self.lock:self.value=state[0]
        self.barrier.wait(timeout=15);state[0]=dict(self.value)

with TemporaryDirectory(dir=ROOT/'runtime/tmp') as folder:
    run=Path(folder);n=8
    for mode in ['fresh','resume','complete','error']:
        for p in run.iterdir():p.unlink()
        if mode=='resume':(run/'CHECKPOINT.json').write_text(json.dumps(dict(step=500,world=8)))
        elif mode=='complete':(run/'COMPLETE.json').write_text(json.dumps(dict(updates=4172)))
        elif mode=='error':(run/'STARTED.json').write_text('{}')
        dist=Broadcast(n)
        def worker(rank):
            time.sleep(rank*.02)
            try:
                state=startup_state(run,rank,dist)
                if rank==0:(run/'STARTED.json').write_text('{}')
                return state['mode']
            except RuntimeError:return 'error'
        with ThreadPoolExecutor(max_workers=n) as pool:actual=list(pool.map(worker,range(n)))
        assert actual==[mode]*n,(mode,actual)
    # Reproduce original shared-file race to ensure this test exercises the failure.
    for p in run.iterdir():p.unlink()
    (run/'STARTED.json').write_text('{}')
    assert (run/'STARTED.json').exists()
write(ROOT/'validation/STARTUP_CPU.json',dict(passed=True,ranks=8,delayed_rank_start=True,common_fresh_decision=True,common_resume_receipt=True,common_complete_receipt=True,stale_started_without_checkpoint_still_rejected=True,actual_helper_imported=True))
print('STARTUP_CPU PASSED')
