"""One late observation; fully optimize its location after the downstream request arrives."""
from future import HERE,TABLES,laws,trees,out,indicator,ind
import numpy as np
from scipy.optimize import linprog
import json

def build(fit,test):
    policy={}; rows=[]; tested=[]
    for i in range(8):
        total=np.zeros(len(trees));evaluation=total.copy()
        policy[i]=[]
        for u in (0,1):
            score=[];audit=[];guesses=[]
            js=[k for k in range(8) if k!=i]
            for j in js:
                values=np.zeros(len(trees));ev=values.copy();decoder=[]
                for v in (0,1):
                    mask=(TABLES[:,i]==u)&(TABLES[:,j]==v)
                    mass=(indicator@(fit*mask)).reshape(-1,4)
                    readout=np.argmax(mass.round(14),axis=1)
                    values+=mass[ind,readout]
                    ev+=(indicator@(test*mask)).reshape(-1,4)[ind,readout]
                    decoder.append(readout)
                score.append(values);audit.append(ev);guesses.append(decoder)
            jstar=np.argmax(np.array(score).round(14),axis=0)
            total+=np.array(score)[jstar,ind];evaluation+=np.array(audit)[jstar,ind]
            policy[i].append([[js[z],int(guesses[z][0][t]),int(guesses[z][1][t])]
                              for t,z in enumerate(jstar)])
        rows.append(total);tested.append(evaluation)
    return np.array(rows),np.array(tested),policy

M,T,code=build(laws[1],laws[2])
n=8
fit=linprog([0]*n+[-1],A_ub=np.column_stack((-M.T,np.ones(len(trees)))),
            b_ub=np.zeros(len(trees)),A_eq=[[1]*n+[0]],b_eq=[1])
assert fit.success
res=linprog(-M.mean(axis=1),A_ub=-M.T,b_ub=np.ones(len(trees))*(fit.fun+1e-10),
            A_eq=[np.ones(n)],b_eq=[1]);assert res.success
private=np.eye(8)[M.mean(axis=1).argmax()]
for label,w in [('private',private),('universal',res.x)]:
    print(label,'fit mean,min',float((w@M).mean()),float(min(w@M)),
          'test mean,min',float((w@T).mean()),float(min(w@T)))
(HERE/'late_child.json').write_text(json.dumps(dict(code=code,private=private.tolist(),
    universal=res.x.tolist()),separators=(',',':')))
