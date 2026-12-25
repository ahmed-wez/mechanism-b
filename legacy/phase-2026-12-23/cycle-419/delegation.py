"""Compare strategic delegation with private commitment on the archived scientific game."""
from pathlib import Path
import sys,json
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-268'))
from assortment import predictions,pay,Scientist,commission,weights,exact_physical_weights
def obedience(u):
    rows=[]
    for a in range(8):
        for b in range(8):
            if a==b:continue
            row=np.zeros((8,8))
            row[a]=u[b]-u[a]
            rows.append(row)
    return np.array(rows)
def evaluate(p,q,z,goal):
    peer=obedience(q.T).transpose(0,2,1)
    constraints=peer if goal=='binding' else np.concatenate((peer,obedience(p if goal=='private' else p+q)))
    g=constraints.reshape(-1,64)
    def lp(v,eq,rhs):
        r=linprog(-v,A_ub=g,b_ub=np.zeros(len(g)),A_eq=eq,b_eq=rhs,bounds=(0,None))
        assert r.success
        assert max(g@r.x)<1e-7 and np.max(np.abs(np.asarray(eq)@r.x-rhs))<1e-7
        return r
    norm=np.ones(64)
    obj=p.ravel()
    r=lp(obj,[norm],[1])
    dual=linprog([0]*len(g)+[1],A_ub=np.column_stack((-g.T,-norm)),b_ub=-obj,
                 bounds=[(0,None)]*len(g)+[(None,None)])
    assert dual.success and abs(dual.fun+r.fun)<1e-8
    eq=[norm,obj]
    rhs=[1,-r.fun]
    return [-r.fun,lp(-z.ravel(),eq,rhs).fun,-lp(z.ravel(),eq,rhs).fun]
def run(prior,law):
    fit,test=predictions(prior,law)
    rows=[]
    for group in combinations(range(8),4):
        a,b=pay(fit,group)
        z,_=pay(test,group)
        p,q,z=a/(4*prior.sum()),b/(4*prior.sum()),z/(4*law.sum())
        row={g:evaluate(p,q,z,g) for g in ('private','team','binding')}
        assert row['binding'][0]+1e-8>=max(row['team'][0],row['private'][0])
        rows.append(dict(group=group,**row))
    return rows
s=Scientist()
commission(s,0,17001)
parent=s
s,_=s.build()
commission(s,1,17002)
s,_=s.build()
law=exact_physical_weights()
out={}
for label,prior in [('parent',weights(parent)),('successor',weights(s)),('exact',law)]:
    rows=run(prior,law)
    out[label]=rows
    print(label,'mean fit,min physical,max physical')
    for g in ('private','team','binding'):
        print(g,np.round(np.mean([r[g] for r in rows],axis=0),6))
    print('team wins/ties/losses',dict(zip(*np.unique([np.sign(round(r['team'][0]-r['private'][0],8)) for r in rows],return_counts=True))))
    print('unambiguous physical wins/losses',sum(r['team'][1]>r['private'][2]+1e-8 for r in rows),sum(r['private'][1]>r['team'][2]+1e-8 for r in rows))
(here/'cases.json').write_text(json.dumps(out,indent=2)+'\n')
