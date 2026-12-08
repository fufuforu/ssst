"""One rank owns the startup decision; publish it before any STARTED writes."""
def startup_state(run,rank,distributed):
    import json
    state=[None]
    if rank==0:
        try:
            if (run/'COMPLETE.json').exists():
                state[0]=dict(mode='complete',receipt=json.loads((run/'COMPLETE.json').read_text()))
            elif (run/'CHECKPOINT.json').exists():
                state[0]=dict(mode='resume',receipt=json.loads((run/'CHECKPOINT.json').read_text()))
            elif (run/'STARTED.json').exists():
                state[0]=dict(mode='error',error='Missing committed recovery; inspect rather than restart')
            else:state[0]=dict(mode='fresh')
        except Exception as error:state[0]=dict(mode='error',error=repr(error))
    distributed.broadcast_object_list(state,src=0)
    if state[0]['mode']=='error':raise RuntimeError(state[0]['error'])
    return state[0]
