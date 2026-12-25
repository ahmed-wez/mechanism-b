from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-268'))
from assortment import predictions,pay,exact_physical_weights
law=exact_physical_weights()
m,_=predictions(law,law)
p,q=(v/(4*law.sum()) for v in pay(m,(0,1,2,5)))
def constraints(a,peer,eps):
    out=[]
    for i in range(8):
        for j in range(8):
            if i==j:continue
            row=np.zeros((8,8))
            row[i]=a[j]-a[i]+eps
            out.append((row.T if peer else row).flatten())
    return out
for eps in [0,0.0001,0.001]:
    for alpha in (0,.25,.5,.75,1,None):
        rows=constraints(q.T,True,eps)
        if alpha is not None:rows+=constraints(p+alpha*q,False,eps)
        r=linprog(-p.flatten(),A_ub=rows,b_ub=np.zeros(len(rows)),A_eq=[np.ones(64)],b_eq=[1])
        if not r.success:
            print(eps,alpha,'infeasible');continue
        prob=r.x.reshape((8,8))
        print(eps,alpha,round(-r.fun,8),round(float((prob*q).sum()),8),
              [(int(i),int(j),round(prob[i,j],4)) for i,j in zip(*np.where(prob>1e-6))] if eps==0 and alpha in (0,1,None) else '')
floor=q[0,4]
for alpha in (0,.75,1,None):
    rows=constraints(q.T,True,0)
    if alpha is not None:rows+=constraints(p+alpha*q,False,0)
    r=linprog(-p.flatten(),A_ub=[*rows,-q.flatten()],b_ub=[*([0]*len(rows)),-floor],
              A_eq=[np.ones(64)],b_eq=[1])
    print('outside',alpha,round(-r.fun,8) if r.success else 'infeasible')
