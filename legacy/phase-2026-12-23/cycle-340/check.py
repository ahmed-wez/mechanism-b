"""Check the selection and ambiguity using direct regressions and constrained labels."""
import json,sys
import numpy as np
from scipy.optimize import linprog
from experiment import data,matrices
a,f=data(sys.argv[1])
out=[]
for row in json.load(open('results.json')):
    k=row['rotation']
    x,z,y=matrices(a[f==k],1)
    target=y[:,0]
    q=np.linalg.qr(x)[0]
    r=z-q@(q.T@z)
    r=r/np.linalg.norm(r,axis=0)
    scores=(r.T@target)**2
    losses=[]
    for j in range(8):
        aug=np.column_stack((x,z[:,j]))
        qj=np.linalg.qr(aug)[0]
        losses.append(sum((target-qj@(qj.T@target))**2))
    assert np.argmin(losses)==row['child']['selection'][0]==np.argmax(scores)
    records=[]
    for j in range(8):
        constraints=np.column_stack((x,np.delete(r,j,axis=1))).T
        limits=[]
        for sign in (1,-1):
            ans=linprog(sign*r[:,j],A_eq=constraints,b_eq=constraints@target,bounds=(0,1),method='highs')
            assert ans.success and max(abs(constraints@(ans.x-target)))<1e-7
            limits.append(float(ans.x@r[:,j]))
        best_other=max(np.delete(scores,j))
        lo,hi=limits
        least=0 if lo<=0<=hi else min(lo**2,hi**2)
        records.append(dict(feature=j,limits=limits,can_win=bool(max(lo**2,hi**2)>best_other),
                            can_lose=bool(least<best_other)))
    out.append(records)
print(json.dumps(out,indent=2))
