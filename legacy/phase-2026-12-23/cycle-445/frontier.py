"""Worst-case private construction given only an integer readout support radius."""
from itertools import product
import numpy as np
from scipy.optimize import linprog
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
x=np.arange(-2,3)
mass=np.array([33,36,198,36,17])/320
enc=np.array(list(product(range(-1,2),repeat=5)))
z=x+enc
prep=enc**2@mass/4
old=mass@np.array([1.25,.25,0,.25,1.25])

def solve(radius):
    errors=np.arange(-radius,radius+1)
    n=len(errors)
    # q indexed by x, preparation, admissible output offset
    q=np.broadcast_to(mass[:,None,None]/n,(5,3,n)).copy()
    index=z[:,:,None]+errors+3+radius
    ny=7+2*radius
    eq=np.repeat(np.eye(15),n,axis=1)
    cuts=[]; seen=set(); specs=[]
    while True:
        weights=q[np.arange(5),enc+1]
        buckets=(np.arange(len(enc))[:,None,None]*ny+index).flatten()
        def grouped(w):
            return np.bincount(buckets,weights=w.flatten(),minlength=len(enc)*ny).reshape(-1,ny)
        totals=grouped(weights)
        means=grouped(weights*z[:,:,None])/np.where(totals>0,totals,1)
        dec=np.rint(means).astype(int)
        err=(z[:,:,None]-dec[np.arange(len(enc))[:,None,None],index])**2
        costs=prep+1/16+(err*weights).sum(axis=(1,2))
        flat=np.rint(z@mass).astype(int)
        const=prep+(z-flat[:,None])**2@mass
        best=np.minimum(costs,const)
        if cuts and -lp.fun-min(best)<1e-9:break
        for j in np.argsort(best)[:32]:
            read=bool(costs[j]<const[j])
            d=dec[j] if read else np.full(ny,flat[j])
            key=(int(j),read,tuple(d))
            if key in seen:continue
            seen.add(key)
            c=np.zeros((5,3,n))
            c[np.arange(5),enc[j]+1]=(z[j,:,None]-d[index[j]])**2+enc[j,:,None]**2/4+read/16
            cuts.append(c.flatten());specs.append((j,read,d))
        lp=linprog(np.r_[np.zeros(15*n),-1],A_ub=np.column_stack((-np.array(cuts),np.ones(len(cuts)))),b_ub=np.zeros(len(cuts)),A_eq=np.column_stack((eq,np.zeros(15))),b_eq=np.repeat(mass,3),bounds=(0,None),method='highs')
        assert lp.success
        q=lp.x[:-1].reshape(5,3,n)
    mix=-lp.ineqlin.marginals
    worst=mass@((mix@np.array(cuts)).reshape(5,3,n).max(axis=2).sum(axis=1))
    assert abs(worst-min(best))<1e-8
    support=[(float(w),enc[j].tolist(),r,d.tolist()) for w,(j,r,d) in zip(mix,specs) if w>1e-10]
    print(radius,old-min(best),old-worst,len(support),len(cuts),flush=True)
    return dict(radius=radius,q=q.tolist(),support=support)
if __name__=='__main__':
    (HERE/'certificates.json').write_text(json.dumps([solve(i) for i in range(2)]))
