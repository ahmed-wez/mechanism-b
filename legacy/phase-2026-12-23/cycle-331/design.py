"""Finite investigators with free use of the same action-dependent observations."""
from itertools import product
import numpy as np
import json
from pathlib import Path
laws={
    'baseline':[[.8,.2],[.2,.8]],
    'changed':[[.8,.2],[.5,.9]],
    'swapped':[[.6,.1],[.2,.8]],
}
def catalogue(n):
    # Normalize names by first-visit breadth-first order and exclude unreachable
    # states. Smaller machines are evaluated separately.
    out=[]
    for entries in product(range(n),repeat=2*n):
        seen={0};i=0
        while i<len(seen):
            for v in entries[2*i:2*i+2]:
                if v>len(seen):break
                seen.add(v)
            else:
                i+=1
                continue
            break
        if i!=n:continue
        for action in product(range(2),repeat=n):
            out.append((action,entries))
    return out

def values(machines,p):
    act=np.array([m[0] for m in machines]); nex=np.array([m[1] for m in machines]).reshape(*act.shape,2)
    n=act.shape[1]
    rows=np.arange(len(act))[:,None]; ix=np.arange(n)
    vals=[]
    for state in (0,1):
        prob=np.asarray(p)[act,state]
        mat=np.broadcast_to(np.eye(n),(len(act),n,n)).copy()
        mat[rows,ix,nex[:,:,0]]-=.8*(1-prob)
        mat[rows,ix,nex[:,:,1]]-=.8*prob
        v=np.linalg.solve(mat,(.2*(act==state))[:,:,None])
        vals.append(v[:,0,0])
    return np.array(vals).T

def summarize(v,keys):
    h=v.sum(1)
    best=np.argmax(h.round(12))
    x,y=v[best]
    # interval of weight ratios r for which x + r*y is maximal.
    lo,hi=0.,float('inf')
    for a,b in v:
        if b>y+1e-10:hi=min(hi,(x-a)/(b-y))
        elif b<y-1e-10:lo=max(lo,(a-x)/(y-b))
    idx=np.argmax((v[:,0]+1.4*v[:,1]).round(12))
    return dict(H=keys[best],P=keys[idx],H_rates=v[best].tolist(),P_rates=v[idx].tolist(),interval=[lo,hi],
                H_score_on_P=float((v[best,0]+1.4*v[best,1])/2.4),
                private_score=float((v[idx,0]+1.4*v[idx,1])/2.4))

if __name__=='__main__':
    cats=[catalogue(n) for n in (1,2,3)]
    out={}
    for name,p in laws.items():
        keys=[];v=[]
        for n,cat in enumerate(cats,1):
            keys.extend(cat);v.extend(values(cat,p))
            out[name+str(n)]=summarize(np.array(v),keys)
    print(json.dumps(out,indent=2))
