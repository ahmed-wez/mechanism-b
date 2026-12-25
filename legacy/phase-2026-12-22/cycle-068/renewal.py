"""Carry physical evidence through four successors with a changing routing regime."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
from adoption import actions,method
from interface import jobs,failures,installed

def replay():
    configs=list(product(range(1,8),repeat=3))
    rows=[]
    for J in jobs:
        read=failures(method['offers'],J)
        answers=method['mapping'][str(read)]
        assert all(a==failures(o,J) for a,o in zip(answers,configs))
        rows.append(answers[configs.index(installed)])
    return rows
def solve(hazard,margin,safe,horizon=4,quote=None,spot=None):
    @lru_cache(None)
    def value(t,p,can_test=True): # probability of triple use before deployment
        if not t:return (F(0),F(0),0)
        best=None
        for cash,miss,learn,desc in actions:
            if spot is not None and (safe or spot<=margin):
                cash=tuple(c-spot*n for c,n in zip(cash,miss))
                miss=(0,0)
            weights=(1-p,p)
            if safe and any(w and m for w,m in zip(weights,miss)):continue
            ret=loss=F(0)
            for i,w in enumerate(weights):
                if not w:continue
                posterior=F(i) if learn else p
                child=value(t-1,hazard+(1-2*hazard)*posterior)
                ret+=w*(cash[i]-margin*miss[i]+child[0])
                loss+=w*(miss[i]+child[1])
            candidate=(ret,-loss,desc[1])
            if best is None or candidate>best:best=candidate
        if can_test and 0<p<1:
            costs=(F(5,16),F(7,16))
            for price in [(1-p)*costs[0]+p*costs[1]]+([quote] if quote is not None else []):
                v0,v1=value(t,F(0),False),value(t,F(1),False)
                candidate=((1-p)*v0[0]+p*v1[0]-price,-((1-p)*v0[1]+p*v1[1]),-1)
                if candidate>best:best=candidate
        return best[0],-best[1],best[2]
    income,miss,cap=value(horizon,F(1,2))
    return dict(hazard=str(hazard),margin=str(margin),safe=safe,cash=str(income),miss=str(miss),initial_reserve=cap,quote=str(quote),spot=str(spot))
if __name__=='__main__':print(json.dumps(dict(replay=replay(),policies=[
    solve(h,m,s) for h in (F(0),F(1,8),F(1,2)) for m in (F(1,4),F(1)) for s in (False,True)]+[solve(F(1,8),F(1),s,quote=q,spot=c) for s in (False,True) for q,c in ((F(1,8),None),(None,F(1,2)),(F(1,32),None))]),indent=2))
