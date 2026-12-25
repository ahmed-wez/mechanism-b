"""Uniform scientific controllers over historical panel laws, with independent-prior dual."""
from pathlib import Path
from itertools import product
import sys,json
import numpy as np
from scipy.optimize import linprog
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-268'))
from assortment import Scientist,commission,weights,exact_physical_weights,TABLES
s=Scientist()
commission(s,0,17001)
parent=weights(s)
s,_=s.build()
commission(s,1,17002)
s,_=s.build()
raw_laws=[parent,weights(s),exact_physical_weights()]
laws=np.array(raw_laws,dtype=float)
laws/=laws.sum(axis=1)[:,None]
def run(target,k):
    # Target is withheld; seven nondestructive readings other than target are possible.
    actions=[(i,a,b) for i in range(8) if i!=target for a,b in product(range(2),repeat=2)]
    y=TABLES[:,target].astype(bool)
    approve=np.array([np.where(TABLES[:,i],b,a) for i,a,b in actions],dtype=bool)
    fp=(approve&~y)@laws.T
    fn=(~approve&y)@laws.T
    private=1-fp-fn
    welfare=1-k*fp-fn
    # Complete portable protective plan. Deterministic first maximum, independent of future law.
    h=int(np.argmax(np.round(welfare.mean(axis=1),12)))
    delta=private-private[h]
    n=len(actions)
    primal=linprog([0]*n+[-1],A_ub=np.column_stack((-delta.T,np.ones(3))),
                   b_ub=np.zeros(3),A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,1)]*n+[(None,None)])
    dual=linprog([0,0,0,1],A_ub=np.column_stack((delta,-np.ones(n))),b_ub=np.zeros(n),
                 A_eq=[[1,1,1,0]],b_eq=[1],bounds=[(0,1)]*3+[(None,None)])
    assert primal.success and dual.success and abs(dual.fun+primal.fun)<1e-8
    mix=primal.x[:-1]
    return dict(target=target,k=k,protective=actions[h],private_baseline=private[h].tolist(),
                clairvoyant=delta.max(axis=0).tolist(),uniform=-primal.fun,prior=dual.x[:3].tolist(),
                mix=[[actions[j],float(mix[j])] for j in np.flatnonzero(mix>1e-8)],
                fp_change=(mix@fp-fp[h]).tolist(),delta=delta,actions=actions,fp=fp,h=h)
if __name__=='__main__':
    rows=[run(t,k) for t in range(8) for k in (1.5,2,4)]
    for r in rows:
        gains=r['clairvoyant']
        if min(gains)>1e-8:
            print(r['target'],r['k'],'min separate',round(min(gains),5),'uniform',round(r['uniform'],5))
    print('strict all separate',sum(min(r['clairvoyant'])>1e-8 for r in rows),'strict uniform',sum(r['uniform']>1e-8 for r in rows))
    (here/'cases.json').write_text(json.dumps([{k:v for k,v in r.items() if k not in ('delta','actions','fp','h')} for r in rows],indent=2)+'\n')
