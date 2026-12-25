"""Enumerate real edit neighborhoods of the inherited focal controller."""
from itertools import product
from fractions import Fraction as F
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-331'))
from design import values,laws
base_act=(1,0);base_next=(1,0,0,1)
codes=list(product(range(2),range(2),range(2),*([range(3)]*6)))
index={c:i for i,c in enumerate(codes)}
rates=values([(c[:3],c[3:]) for c in codes],laws['swapped'])
H=np.round(rates.mean(1),12)
P=np.round((rates[:,0]+1.4*rates[:,1])/2.4,12)
neighbors=[]
for c in codes:
    neighbors.append([index[c[:i]+(v,)+c[i+1:]] for i in range(9) for v in range(2 if i<3 else 3) if c[i]!=v])
N=np.array(neighbors)
def projects(c,which):
    proj=[0,1,which]
    return all(c[i]==base_act[proj[i]] and all(proj[c[3+2*i+b]]==base_next[2*proj[i]+b] for b in (0,1)) for i in range(3))
seeds=[i for i,c in enumerate(codes) if any(projects(c,j) for j in (0,1))]
def path_values(score,horizon,allowed=None):
    v=score.copy();trace=[]
    edges=np.column_stack((np.arange(len(v)),N))
    for _ in range(horizon):
        vals=v[edges].copy()
        if allowed is not None: vals[~allowed]=-np.inf
        idx=vals.argmax(axis=1)
        nxt=edges[np.arange(len(v)),idx]
        v=v[nxt];trace.append(nxt)
    return v,trace
def summary():
    edges=np.column_stack((np.arange(len(P)),N))
    out={'seeds':len(seeds),'original':[H[seeds[0]],P[seeds[0]]],'final':[H.max(),P.max()]}
    for k in range(5):
        row={}
        for name,goal,allowed in [('H',H,None),('P',P,None),('P_monotone',P,P[edges]>=P[:,None]),('P_H_monotone',P,H[edges]>=H[:,None])]:
            v,trace=path_values(goal,k,allowed)
            row[name]=float(v[seeds].max())
        out[k]=row
    vh,_=path_values(H,1);vp,_=path_values(P,1)
    hs=[s for s in seeds if vh[s]==vh[seeds].max()]
    ps=[s for s in seeds if vp[s]==vp[seeds].max()]
    out['split']={'h_best':len(hs),'p_best':len(ps),'both':len(set(hs)&set(ps)),
        'h_example':list(codes[hs[0]]),'p_example':list(codes[ps[0]])}
    return out
if __name__=='__main__':print(json.dumps(summary(),indent=2))
