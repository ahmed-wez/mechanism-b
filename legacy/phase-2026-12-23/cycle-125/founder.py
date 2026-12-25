"""Exact dynamic planning over an unknown resampling kernel and measured action images."""
from fractions import Fraction as F
from itertools import product
import json
import numpy as np
from instrument import library

JOBS=list(product((0,64,191,255),(0,255)))
def solve(Y,n,w=F(0),coarse=False,jobs=JOBS):
    if coarse:Y=Y[:,[0,-1]]
    K,A=Y.shape;whole=2**K-1
    groups=np.zeros((whole+1,A,K),int)
    base=np.zeros((whole+1,len(jobs),A,2),np.int64)
    for s in range(1,whole+1):
        ids=[j for j in range(K) if s>>j&1]
        y=Y[ids]
        for col in range(A):
            parts={}
            for j in ids:
                v=Y[j,col];parts[v]=parts.get(v,0)|(1<<j)
            groups[s,col,:len(parts)]=list(parts.values())
        for i,(t,m) in enumerate(jobs):
            base[s,i,:,0]=((y-t)**2).sum(0);base[s,i,:,1]=((y-m)**2).sum(0)
    values=np.zeros((whole+1,2),np.int64);history=[]
    for step in range(1,n+1):
        nxt=np.zeros_like(values)
        for s in range(1,whole+1):
            q=base[s]*len(jobs)**(step-1)+values[groups[s]].sum(1)
            ix=np.lexsort((np.broadcast_to(np.arange(A),q.shape[:2]),q[:,:,1],
                           q[:,:,0]*w.denominator+q[:,:,1]*w.numerator),axis=1)[:,0]
            chosen=q[np.arange(len(jobs)),ix];nxt[s]=chosen.sum(0)
            if s==whole:
                col=int(ix[1]);y=Y[:,col];stage_loss=float(np.mean(y*y))/255**2
                immediate=base[s,:,:,0]*w.denominator+base[s,:,:,1]*w.numerator
                excess=(immediate[np.arange(len(jobs)),ix]-immediate.min(1))/(w.denominator*K*255**2)
                history.append(dict(research_costs=excess.tolist(),slots=step,expected_total_loss=(nxt[s]/(K*len(jobs)**step*255**2)).tolist(),
                            initial_dark_job=dict(command=col if not coarse else col*255,
                              distinct_readings=len(set(y.tolist())),levels=y.tolist(),paid_loss=stage_loss),
                            initial_commands=[int(v) if not coarse else int(v)*255 for v in ix]))
        values=nxt
    return history

def threshold(Y):
    limits=[]
    for row in Y:
        ys=np.unique(row);ks=[]
        for t,m in JOBS:
            p=(ys-t)**2;h=(ys-m)**2;best=p.min();hh=h[p==best].min()
            ks.extend(F(int(i-best),int(hh-j)) for i,j in zip(p,h) if j<hh)
        limits.append(str(min(ks)) if ks else None)
    return limits

if __name__=='__main__':
    _,Y=library(8)
    print(json.dumps(dict(coarse=solve(Y,4,coarse=True),private=solve(Y,4),
                        caring=solve(Y,4,F(1,10)),coarse_weight_crossings=threshold(Y[:,[0,-1]]),
                        compiled_weight_crossings=threshold(Y)),indent=2))
