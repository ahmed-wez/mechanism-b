"""Sharp loss-change intervals from finite translated observations; active acquisition."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from sweep import ROOT,device,scenes

def qualify(seed):
    x,_=device(seed,True,True)
    p,m,t,person=scenes(seed,1024);base=(p+m)/2
    _,s,v=np.linalg.svd(x[0]-x[1],full_matrices=False)
    B=v[s<1e-10].T;Z=x@B;_,s,v=np.linalg.svd(Z.reshape(-1,B.shape[1]),full_matrices=False)
    Z=x@(B@v.T*(np.sqrt(p.size)/s))
    rng=np.random.default_rng(seed+150)
    grid=np.arange(-24,25)/20
    shifts=np.arange(-30,31)/20
    A=np.minimum((shifts[:,None]+grid)**2,.09)
    # The calibration atlas is obtained by presenting known displaced standards.
    n=len(grid); c=np.r_[grid**2,-grid**2]
    rows=np.column_stack([A,-A]);units=np.kron(np.eye(2),np.ones(n))
    def discretize(values):return np.clip(np.rint(20*values).astype(int),-24,24)+24
    default=discretize(base-person)
    def probabilities(codes):return np.bincount(codes.ravel(),minlength=n)/codes.size
    old=probabilities(default)
    results=[]
    for rep in range(16):
        z=rng.normal(size=B.shape[1]);z*=rng.uniform(.02,.25)/np.linalg.norm(z)
        codes=discretize(base+Z@z-person);new=probabilities(codes)
        read=A@(new-old);truth=float((new-old)@grid**2)
        def tests(method):
            indices=[30];limits=[]
            for step in range(61):
                eq=np.vstack((units,rows[indices]))
                rhs=np.r_[1,1,read[indices]]
                lo=linprog(c,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs')
                hi=linprog(-c,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs')
                assert lo.success and hi.success
                lower,upper=lo.fun,-hi.fun
                assert lower-2e-7<=truth<=upper+2e-7
                limits.append([lower,upper])
                if lower>1e-7 or upper<-1e-7 or len(indices)==61:break
                free=[i for i in range(len(shifts)) if i not in indices]
                if method=='witness':
                    scores=abs(rows@(hi.x-lo.x))
                    index=max(free,key=lambda j:(scores[j],-abs(shifts[j])))
                else:index=min(free,key=lambda j:abs(shifts[j]))
                indices.append(index)
            return dict(queries=len(indices),offset_energy=float(np.sum(shifts[indices]**2)),
                first_interval=limits[0],last_interval=limits[-1],indices=indices)
        results.append(dict(truth=truth,clipped=float(read[30]),witness=tests('witness'),near_first=tests('near')))
    return results
if __name__=='__main__':
    out={s:qualify(s) for s in (171000,172000,173000,174000)}
    (ROOT/'identified.json').write_text(json.dumps(out,indent=2)+'\n')
    z=sum(out.values(),[])
    for key in ('witness','near_first'):
        print(key,np.mean([r[key]['queries'] for r in z]),max(r[key]['queries'] for r in z),
              np.mean([r[key]['offset_energy'] for r in z]))
