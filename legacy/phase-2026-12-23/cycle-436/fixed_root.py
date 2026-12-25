"""Hold old first actions and future menus fixed while reallocating loss across branches."""
from itertools import product
import json
import numpy as np
from scipy.optimize import linprog
from science import HERE,COST,TABLES,laws
from repair import replay

records=json.loads((HERE/'controllers.json').read_text())
for t in range(8):
    ancestor=records[f'{t},1']['ancestral']
    ceilings=np.array([ancestor[k] for k in ('fp','fn','reads')]).T@np.array([4,1,COST])
    options=[];loss=[];groups=[];local_caps=[]
    for plan,w in ancestor['policy']:
        i=plan[0]
        for o in ((0,1) if i>=0 else (0,)):
            mask=TABLES[:,i]==o if i>=0 else np.ones(256,dtype=bool)
            group=[]
            for j in [-1]+[z for z in range(8) if z not in (t,i)]:
                for a in (0,1):
                    b=a if j<0 else 1-a
                    act=np.full(256,a) if j<0 else np.where(TABLES[:,j],b,a)
                    y=TABLES[:,t]
                    cost=4*((act==1)&(y==0))+((act==0)&(y==1))+COST*(int(i>=0)+int(j>=0))
                    group.append(len(loss));loss.append(w*(laws@(mask*cost)))
                    options.append((i,o,w,(j,a,b)))
            groups.append(group)
            old=plan[o+1][1] if i>=0 else plan[1]
            local_caps.append(loss[group[old]])
    eq=np.zeros((len(groups),len(loss)+1))
    for k,g in enumerate(groups):eq[k,g]=1
    raw=np.array(loss).T
    ub=np.vstack((np.column_stack((raw,-np.ones(3))),np.column_stack((raw,np.zeros(3)))))
    fit=linprog([0]*len(loss)+[1],A_ub=ub,b_ub=[0,0,0,*ceilings],A_eq=eq,b_eq=np.ones(len(eq)))
    assert fit.success
    branches=[dict(first=i,obs=o,weight=w,program=[(opt,fit.x[k])])
              for k,(i,o,w,opt) in enumerate(options) if fit.x[k]>1e-12]
    out=replay(t,branches)@np.array([4,1,COST])
    assert abs(max(out)-fit.fun)<1e-8
    extra=[]
    for indices,cap in zip(groups,local_caps):
        for r in range(3):
            bound=np.zeros(len(loss)+1)
            bound[indices]=raw[r,indices]-cap[r]
            extra.append(bound)
    local=linprog([0]*len(loss)+[1],A_ub=np.vstack((ub,extra)),
                  b_ub=[0,0,0,*ceilings,*np.zeros(len(extra))],A_eq=eq,b_eq=np.ones(len(eq)))
    assert local.success
    print(t,'fixed-first global and branchwise optimum',fit.fun,local.fun)
