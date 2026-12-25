"""Redeploy with ancestral whole-plan promises and successor's enlarged research menu."""
import json
import numpy as np
from scipy.optimize import linprog
from science import build,HERE,COST
from repair import replay,as_branches

old=json.loads((HERE/'controllers.json').read_text())
compiled={}
for t in range(8):
    anc=old[f'{t},1']['ancestral']
    ceilings=np.array([anc[k] for k in ('fp','fn','reads')]).T@np.array([4,1,COST])
    plans,features,_=build(t,2)
    loss=4*features[:,0]+features[:,1]+COST*features[:,2]
    # Objective: best worst-case score while also protecting EACH original regime.
    rows=np.vstack((np.column_stack((loss.T,-np.ones(3))),np.column_stack((loss.T,np.zeros(3)))))
    fit=linprog([0]*len(plans)+[1],A_ub=rows,b_ub=[0,0,0,*ceilings],
                A_eq=[[1]*len(plans)+[0]],b_eq=[1])
    assert fit.success
    compiled[t]=dict(ceilings=ceilings.tolist(),
                     policy=[(plans[i],float(fit.x[i])) for i in np.flatnonzero(fit.x[:-1]>1e-10)])
path=HERE/'global_successors.json'
path.write_text(json.dumps(compiled,indent=1))
for key,rec in json.loads(path.read_text()).items():
    t=int(key)
    features=replay(t,list(as_branches(rec['policy'])))
    loss=features@np.array([4,1,COST])
    assert np.all(loss<=np.array(rec['ceilings'])+1e-8)
    print(t,'global per-law promises, max loss',round(max(loss),7),'losses',loss.tolist())
r=old['3,2']
for key in ('ancestral','replan','best_tie','private'):
    print('target 3',key,'fp',r[key]['fp'],'fn',r[key]['fn'],'reads',r[key]['reads'])
