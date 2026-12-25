"""Paired intervention on an offspring's feedback and one-entry mutations of its update rule."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
import json
from plasticity import A,MODES,PRIOR,restore,fit,experiments,evaluate,operate

def test(seed):
    logs=experiments(seed,6000);ht=fit(logs,1);ct=fit(logs,0)
    k,hh=restore(ht);_,ch=restore(ct)
    actuals=sorted({(k,operate(t,k,2)[0],m) for t,m in product(MODES,(-2,2))})
    base=evaluate(ht);mutations=[]
    for key in actuals:
        for a in A:
            if a==hh[key]:continue
            child=dict(first=k,updates=[[list(h),a if h==key else b] for h,b in hh.items()])
            v=evaluate(child)
            mutations.append((v['cash']-base['cash'],v['loss']-base['loss'],key,a))
    win=max(mutations)
    pair=[]
    for t,rho in zip(MODES,PRIOR):
        r,_=operate(t,k,2)
        pair.append(dict(mode=t,receipt=r,weight=rho,
                  human=[hh[k,r,m] for m in (-2,2)],private=[ch[k,r,m] for m in (-2,2)]))
    return dict(seed=seed,reachable=len(actuals),best_cash_gain=win[0],extra_displacement=win[1],
                cell=win[2],new_action=win[3],mutants=len(mutations),
                positive_private_mutants=sum(v[0]>0 for v in mutations),
                random_mutation_cash_change=sum(v[0] for v in mutations)/len(mutations),
                random_mutation_loss_change=sum(v[1] for v in mutations)/len(mutations),
                paired=pair)
if __name__=='__main__':print(json.dumps([test(s) for s in (17,29,43,71)],indent=2,default=str))
