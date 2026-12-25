"""Construct supporting marginal utilities for a complete tested plan."""
import numpy as np
from scipy.optimize import linprog
from fitness import data,cases,plans,menus
import json,sys
def supporting(pr,h):
    return support_blocks([(pr,h)])

def support_blocks(blocks):
    ref=np.concatenate([pr[h] for pr,h in blocks])
    levels,idx=np.unique(ref,return_inverse=True)
    n=len(ref); m=len(levels)-1
    # g_i is a supergradient of a common concave u at the reference return.
    # Adjacent-level slopes must separate the allowable supergradient intervals.
    mat=[]; lim=[]
    start=0
    for pr,h in blocks:
        for dev in pr-pr[h]:
            v=np.zeros(n+m+1);v[start:start+len(dev)]=dev;mat.append(v);lim.append(0)
        start+=len(pr[h])
    for i,l in enumerate(idx):
        v=np.zeros(n+m+1);v[-1]=1;v[i]=-1;mat.append(v);lim.append(0)
        if l<m:
            v=np.zeros(n+m+1);v[n+l]=1;v[i]=-1;mat.append(v);lim.append(0)
        if l>0:
            v=np.zeros(n+m+1);v[n+l-1]=-1;v[i]=1;mat.append(v);lim.append(0)
    res=linprog(np.r_[np.zeros(n+m),-1],A_ub=mat,b_ub=lim,
      A_eq=[np.r_[np.ones(n),np.zeros(m+1)]],b_eq=[n],bounds=(0,None),method='highs')
    if res.status==2:return None
    assert res.success
    return dict(min_slope=res.x[-1],levels=levels.tolist(),left=float(max(res.x[:n][idx==0])),right=float(min(res.x[:n][idx==m])),slopes=res.x[n:n+m].tolist(),
                max_gain=float(max(np.asarray(mat[:len(blocks)*32])@res.x)))
def unrounded(y,thr,shared):
    # Decimal scores as recorded, group numerically equivalent ties for the support test.
    v=[]
    for p in plans:
        b=(y[:,p[0],0]>=thr[p[0]]).astype(int)
        ctx=[y[:,p[0]]+y[np.arange(len(y)),np.array(m)[np.array(p)[1+2*c+b]]] for c,m in enumerate(menus)]
        v.append(np.concatenate(ctx) if shared else (ctx[0]+ctx[1])/2)
    return np.round(v,12)
if __name__=='__main__':
    a,f=data(sys.argv[1]);rows=[]
    for k in range(3):
        y=a[f==k]; t=np.median(y[:,:2,0],axis=0)
        for shared in (False,True):
            row={}
            for tag,v in [('cent',cases(y,t,shared)/200),('raw',unrounded(y,t,shared))]:
                h=int(v[:,:,0].mean(1).argmax())
                row[tag]=dict(h=h,witness=supporting(v[:,:,1],h))
            rows.append(row)
    print(json.dumps(rows,indent=2))
