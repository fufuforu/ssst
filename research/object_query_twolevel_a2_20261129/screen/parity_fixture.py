"""Validation-only shared observations, with exact input/order checks.

This fixture rejects use with autograd enabled. It never wraps the temporal
Object/Spatial decoder, matching, GRU, identity allocation or model state.
"""
from collections import Counter
import torch


def clone_tree(value,cpu=False):
    if torch.is_tensor(value):return value.detach().cpu().clone() if cpu else value.detach().clone()
    if isinstance(value,dict):return {k:clone_tree(v,cpu) for k,v in value.items()}
    if isinstance(value,list):return [clone_tree(v,cpu) for v in value]
    if isinstance(value,tuple):return tuple(clone_tree(v,cpu) for v in value)
    return value


def assert_same(expected,actual,path='input'):
    if torch.is_tensor(expected):
        assert torch.is_tensor(actual),path+' type'
        assert expected.dtype==actual.dtype and expected.shape==actual.shape,path+' dtype/shape'
        assert torch.equal(expected,actual.detach().cpu()),path+' values'
    elif isinstance(expected,dict):
        assert isinstance(actual,dict) and expected.keys()==actual.keys(),path+' keys'
        for key in expected:assert_same(expected[key],actual[key],path+'.'+str(key))
    elif isinstance(expected,(list,tuple)):
        assert type(expected) is type(actual) and len(expected)==len(actual),path+' structure'
        for i,(a,b) in enumerate(zip(expected,actual)):assert_same(a,b,path+'.'+str(i))
    else:assert expected==actual,path+' metadata'


class SharedObservations:
    def __init__(self,targets):
        # label, owner, method name, whether owner is a class-level method
        self.targets=targets;self.saved=[];self.entries=[];self.mode='record';self.position=0
    def __enter__(self):
        assert not torch.is_grad_enabled(),'Observation fixtures are forbidden during training/backward'
        for label,owner,attribute,class_method in self.targets:
            had=attribute in vars(owner);raw=vars(owner).get(attribute);original=getattr(owner,attribute)
            self.saved.append((owner,attribute,had,raw))
            setattr(owner,attribute,self.wrapper(label,original,class_method))
        return self
    def wrapper(self,label,original,class_method):
        def call(*args,**kwargs):
            assert not torch.is_grad_enabled(),'Observation fixture cannot be used in a training graph'
            inputs=args[1:] if class_method else args
            renderer=args[0].native if class_method else None
            if self.mode=='record':
                before=clone_tree((inputs,kwargs),cpu=True)
                output=original(*args,**kwargs)
                self.entries.append((label,before,clone_tree(output),renderer))
                return output
            assert self.position<len(self.entries),'Unexpected extra observation call: '+label
            expected,before,output,expected_renderer=self.entries[self.position]
            assert label==expected,'Observation order differs: '+label+' vs '+expected
            assert renderer is expected_renderer,'Renderer identity differs'
            assert_same(before,(inputs,kwargs),label)
            self.position+=1
            return clone_tree(output)
        return call
    def replay(self):
        assert self.mode=='record' and self.entries,'Nothing was recorded'
        self.mode='replay';self.position=0
    def report(self):
        return dict(calls=len(self.entries),by_operation=dict(Counter(e[0] for e in self.entries)),
            replayed_calls=self.position,exact_observation_inputs=True,
            temporal_modules_recomputed=True,training_use_forbidden=True)
    def __exit__(self,kind,error,tb):
        try:
            if kind is None and self.mode=='replay':assert self.position==len(self.entries),'Missing observation calls'
        finally:
            for owner,attribute,had,raw in reversed(self.saved):
                if had:setattr(owner,attribute,raw)
                else:delattr(owner,attribute)
        return False
