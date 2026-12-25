"""Choose whether and how to commission an unknown renderer before a batch settles."""
from functools import lru_cache
import json
import numpy as np
from instrument import library

def evaluate(Y,targets,w):
    K,A=Y.shape;whole=(1<<K)-1;part={};flow={}
    for s in range(1,whole+1):
        ids=[i for i in range(K) if s>>i&1];y=Y[ids];rows=[];experiment={}
        for t in targets:
            for m in (0,255):
                private=np.sum((y-t)**2,axis=0);human=np.sum((y-m)**2,axis=0)
                j=np.lexsort((human,private*10+w*human))[0]
                rows.append([private[j],human[j]])
        # A calibration slot delivers no output: both normalized scores zero.
        flow[s]=1-np.mean(rows,axis=0)/(255**2*len(ids))
        for j in range(A):
            blocks=tuple(sorted(sum(1<<i for i in ids if Y[i,j]==v) for v in set(y[:,j])))
            if len(blocks)>1:experiment.setdefault(blocks,j)
        part[s]=experiment
    def value(v):return 10*v[0]+w*v[1]
    @lru_cache(None)
    def plan(s,n):
        best=flow[s]*n;j=None;reads=0.
        if n>1:
            for blocks,probe in part[s].items():
                vec=np.zeros(2);spent=1.
                for t in blocks:
                    prob=t.bit_count()/s.bit_count();pay,_,more=plan(t,n-1)
                    vec+=prob*pay;spent+=prob*more
                if value(vec)>value(best)+1e-9:best,j,reads=vec,probe,spent
        return best,j,reads
    oracle=np.mean([flow[1<<i] for i in range(K)],axis=0)
    if value(oracle-flow[whole])<1e-10:return dict(first_profitable=None,baseline=flow[whole].tolist(),oracle=oracle.tolist())
    hi=2
    while plan(whole,hi)[1] is None:
        hi*=2
        if hi>10**8:raise ValueError('threshold exceeds search range')
    lo=0
    while hi-lo>1:
        mid=(hi+lo)//2
        if plan(whole,mid)[1] is None:lo=mid
        else:hi=mid
    pay,j,reads=plan(whole,hi)
    return dict(first_profitable=hi,command=int(j),response=Y[:,j].tolist(),expected_reads=reads,
                increment=(pay-hi*flow[whole]).tolist(),baseline=flow[whole].tolist(),oracle=oracle.tolist())
if __name__=='__main__':
    _,Y=library(8)
    print(json.dumps({str((grid,w)):evaluate(Y,[0,64,191,255] if grid==4 else range(0,256,17),w)
                      for grid in (4,16) for w in (0,1)},indent=2))
