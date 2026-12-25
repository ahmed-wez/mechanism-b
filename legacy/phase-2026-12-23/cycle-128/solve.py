"""Optimal binary-report mechanisms with hidden inquiry, exit and receiver obedience."""
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from discovery import world

root=Path(__file__).resolve().parent
actions=np.array([-.22,0,.22])

def moments(y,signals):
    losses=(y[:,:,None]-actions)**2
    return {k:np.stack([losses[b==i].sum(axis=0)/len(y) for i in (0,1)]) for k,b in signals.items()}

def optimize(mom,experiment,w,fee,commit):
    # Variables are the three action probabilities following each binary report.
    selected=mom[experiment]
    def cost(e):
        return fee*(e!='none')
    def response(e,mapping):
        coef=np.zeros((2,3))
        outside=cost(e)
        for i,r in enumerate(mapping):
            if r==2:
                outside+=mom[e][i,1,1]
            else:
                coef[r]+=mom[e][i,1]
        return coef.ravel(),outside
    honest,base=response(experiment,(0,1))
    rows=[];bounds=[]
    for e in mom:
        for mapping in product(range(3),repeat=2):
            alt,offset=response(e,mapping)
            rows.append(honest-alt);bounds.append(offset-base)
    if not commit:
        util=selected[:,0]+w*selected[:,1]
        for a,b in product(range(3),repeat=2):
            if a!=b:
                row=np.zeros((2,3));row[:,a]=util[:,a]-util[:,b]
                rows.append(row.ravel());bounds.append(0)
    eq=np.kron(np.eye(2),np.ones(3))
    res=linprog(selected[:,0].ravel(),A_ub=rows,b_ub=bounds,A_eq=eq,b_eq=[1,1],
                bounds=(0,1),method='highs')
    if res.status==2:return None
    assert res.success
    return dict(experiment=experiment,private=res.fun,recipient=float(honest@res.x+base),
        gross_recipient=float(honest@res.x),table=res.x.reshape(2,3).tolist(),
        violation=float(max(max(np.array(rows)@res.x-bounds),0)))

def main():
    results=[]
    for seed in (141000,142000,143000,144000):
        y,s=world(seed)
        for setting in ("original","shared_field"):
         targets=y.copy()
         if setting=="shared_field":targets[:,1]=targets[:,0]+.20
         m=moments(targets,s)
         for fee in (0,.002,.01):
            for w in (0,.25,1,'commit'):
                candidates=[optimize(m,e,0 if w=='commit' else w,fee,w=='commit') for e in m]
                good=[c for c in candidates if c is not None]
                outside=(targets**2).mean(axis=0)
                best=min(good,key=lambda x:x['private'])
                results.append(dict(setting=setting,seed=seed,fee=fee,w=w,best=best,feasible=good,
                    decline=outside.tolist()))
    (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
