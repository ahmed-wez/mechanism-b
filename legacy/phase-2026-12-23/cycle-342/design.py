"""Acquire a diagnostic request design on one classroom rotation, transfer its menu."""
from itertools import combinations
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
from beliefs import data,PLANS
pairs=list(combinations(range(4),2))
menus=list(combinations(pairs,2))
def constraints(y,s,menu):
    n=len(y);scores=[]
    for p in PLANS:
        reward=y[:,p[0]].copy()
        for c in range(2):
            actions=np.array(menu[c])[p[1+2*c+s[:,p[0]]]]
            reward+=y[np.arange(n),actions]*.5
        scores.append(reward)
    v=np.stack(scores)
    ref=int(np.argmax(v[:,:,0].mean(1)))
    return v[:,:,1]-v[ref,:,1],ref

def minimum_tv(delta):
    # Only distinct deviation vectors matter. Signed losses need no artificial margin.
    delta=np.unique(delta,axis=0)
    n=delta.shape[1]
    mat=np.vstack([np.c_[delta,np.zeros_like(delta)],np.c_[np.eye(n),-np.eye(n)],
                  np.c_[-np.eye(n),-np.eye(n)]])
    opt=linprog(np.r_[np.zeros(n),np.ones(n)/2],A_ub=mat,b_ub=np.r_[np.zeros(len(delta)),
        np.ones(n)/n,-np.ones(n)/n],A_eq=[np.r_[np.ones(n),np.zeros(n)]],b_eq=[1],method='highs')
    if opt.status==2:return None
    assert opt.success and max(delta@opt.x[:n])<1e-7
    return float(opt.fun)
a,f=data(sys.argv[1])
packet=None
rows=[]
for k in range(3):
    y=a[f==k];s=(y[:,:2,0]>=np.median(y[:,:2,0],axis=0)).astype(int)
    cases=[constraints(y,s,m) for m in menus]
    ds=[v[0] for v in cases]
    if packet is None:
        first=[minimum_tv(v) for v in ds]
        sortkey=lambda v:float('inf') if v is None else v
        j=max(range(len(ds)),key=lambda i:sortkey(first[i]))
        rest=[minimum_tv(np.vstack((ds[j],v))) for v in ds]
        l=max((i for i in range(len(ds)) if i!=j),key=lambda i:sortkey(rest[i]))
        packet=json.dumps([j,l])
    indices=json.loads(packet)
    rows.append(dict(rotation=k,selected=[menus[j] for j in indices],
                     min_TV_selected=minimum_tv(np.vstack([ds[j] for j in indices])),
                     min_TV_all=minimum_tv(np.vstack(ds)),optimal_plans=[v[1] for v in cases]))
print(json.dumps(rows,indent=2))
