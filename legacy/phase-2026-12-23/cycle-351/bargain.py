"""Compare all randomized shared policies against each private owner's own outside policy."""
import json,sys
import numpy as np
from scipy.optimize import linprog
from fusion import load,JOBS,make_table,Packet,F
(tr,va,te),_,_=load(sys.argv[1])
def vals(y,j):
    a,b,n,m=make_table(y,j)
    return np.stack((a/n,b/m))
def outside(phase,evaluate):
    return np.mean([[vals(evaluate,j)[g,vals(phase,j)[g].argmax()] for g in (0,1)] for j in JOBS],axis=0)
v=np.concatenate([vals(va,j) for j in JOBS],axis=1)/3
t=np.concatenate([vals(te,j) for j in JOBS],axis=1)/3
rows=[]
for training in (tr,va):
    ref=outside(training,va);testref=outside(training,te)
    sol=linprog(np.r_[np.zeros(288),-1],A_ub=np.c_[-v,np.ones(2)],b_ub=-ref,
                A_eq=np.c_[np.kron(np.eye(3),np.ones(96)),np.zeros(3)],b_eq=np.ones(3),
                bounds=[(0,None)]*288+[(None,None)],method='highs')
    assert sol.success
    rows.append(dict(validation_margin=sol.x[-1],test_delta=(t@sol.x[:-1]-testref).tolist(),
                     nonzero=int(sum(sol.x[:-1]>1e-9))))
print(json.dumps(rows,indent=2))
