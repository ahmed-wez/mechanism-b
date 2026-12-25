"""Objective-specific and objective-neutral online compilation from signed moments."""
from functools import cache
from itertools import combinations,product
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

HERE=Path(__file__).resolve().parent
data=load_digits()
fit,hold=train_test_split(np.arange(len(data.target)),test_size=.35,random_state=477,stratify=data.target)
initial,new=train_test_split(fit,test_size=.5,random_state=478,stratify=data.target[fit])
raw=data.images.reshape(-1,4,2,4,2).sum(axis=(2,4)).reshape(-1,16)
threshold=np.median(raw[initial],axis=0)
x=raw>threshold
label=data.target%2
def features(depth):
    return [tuple(js) for k in range(depth+1) for js in combinations(range(16),k)]
def collect(ids,depth):
    keys=features(depth)
    yes=np.array([x[ids][:,js].all(axis=1) for js in keys])
    pos=yes[:,label[ids]==1].sum(axis=1)
    neg=yes[:,label[ids]==0].sum(axis=1)
    return (pos-2*neg).astype('<i2'),(pos+neg).astype('<i2')
def compile_rule(keys,values,depth):
    table=dict(zip(keys,map(int,values)))
    @cache
    def cell(h):
        on=[i for i,v in h if v]
        off=[i for i,v in h if not v]
        return sum((-1)**k*table[tuple(sorted(on+list(ss)))] for k in range(len(off)+1) for ss in combinations(off,k))
    @cache
    def design(h):
        score=cell(h)
        best=(max(0,score),int(score>0))
        if len(h)==depth:return best
        for i in range(16):
            if any(i==j for j,_ in h):continue
            left,right=[design(tuple(sorted(h+((i,b),)))) for b in (0,1)]
            if left[0]+right[0]>best[0]:
                best=(left[0]+right[0],(i,left[1],right[1]))
        return best
    return design(())
def replay(tree,ids):
    tp=fp=reads=0
    for i in ids:
        node=tree
        while isinstance(node,(list,tuple)):
            j,lo,hi=node
            node=hi if x[i,j] else lo
            reads+=1
        if node:
            if label[i]:tp+=1
            else:fp+=1
    return dict(tp=tp,fp=fp,reads=reads,n=len(ids),target=int(sum(label[ids])))
def run():
    out={}
    for depth in (2,3):
        keys=features(depth)
        sm,tm=collect(initial,depth)
        # Serialize, reload, and update using only the newly supplied specimen records.
        dest=HERE/f'parent-{depth}.bin'
        dest.write_bytes(sm.tobytes()+tm.tobytes())
        old_s,old_t=np.frombuffer(dest.read_bytes(),dtype='<i2').astype(int).reshape(2,-1)
        ds,dt=collect(new,depth)
        s,t=old_s+ds,old_t+dt
        assert all((s+2*t)%3==0)
        private=(2*s+t)//3  # n_pos - n_neg
        assert all(private==((2*(s+2*t)//3)-t))
        cases={}
        for tag,values,penalty in [('initial_protective',old_s,2),('child_protective',s,2),('child_private',private,1)]:
            optimum,tree=compile_rule(keys,values,depth)
            base=initial if tag.startswith('initial') else fit
            training=replay(tree,base)
            assert optimum==training['tp']-penalty*training['fp']
            cases[tag]=dict(optimum=optimum,tree=tree,fit=training,test=replay(tree,hold))
        out[depth]=dict(moments=len(keys),parent_bytes=dest.stat().st_size,cases=cases)
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
