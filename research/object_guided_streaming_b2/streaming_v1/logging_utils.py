# SPDX-License-Identifier: Apache-2.0
"""Numeric reductions and TensorBoard, all indexed by optimizer update."""
import math


def flatten_scalars(value,prefix=''):
    out={}
    for key,item in value.items():
        name=prefix+'/'+key if prefix else key
        if isinstance(item,dict):out.update(flatten_scalars(item,name))
        elif isinstance(item,(int,float)) and math.isfinite(item):out[name]=float(item)
    return out


class ScalarMean:
    def __init__(self):self.sums={};self.count=0
    def add(self,metrics):
        flat=flatten_scalars(metrics)
        if self.count and set(flat)!=set(self.sums):raise ValueError('Metric schema changed within optimizer update')
        for name,value in flat.items():self.sums[name]=self.sums.get(name,0.)+value
        self.count+=1
    def mean(self):
        if not self.count:raise ValueError('Empty metrics group')
        return {key:value/self.count for key,value in self.sums.items()}


def write_scalars(writer,values,step):
    for name,value in sorted(values.items()):writer.add_scalar(name,value,step)
    # Explicitly flush each optimizer update; shared-I/O failures propagate with
    # their exact traceback and JSONL/checkpoints remain available for recovery.
    writer.flush()
