"""Stress the settlement when research can change demand or the follow-up signal errs."""
from fractions import Fraction as F
from itertools import product
from revision import train
from investigation import winners
import json
def run():
    u=train((0,1,2));fees=(F(9,8),F(5,4),F(11,8))
    # Family's normalized utility under fixed beneficiary-fair prices, with no
    # compensation to the displaced independent seller. The secondary is worth 2.
    private=[[2 if x==1 else x for x in row] for row in u]
    count=0;worst=0;witness=None
    for x in range(1,15):
        for y in range(1,16-x):
            p=[F(w,16) for w in (x,y,16-x-y)]
            best=winners(u,p,fees,max(fees))[0][0]
            alt=winners(private,p,fees,max(fees))
            cashbest=max(sum(p[s]*u[act[s]][s] for s in range(3))-(fees[t] if t!=None else 0) for _,t,act in alt)
            regret=best-cashbest
            count+=bool(regret)
            if regret>worst:worst=regret;witness=p
    # Stable exogenous state offsets break when a founder can pay to shift source.
    c=(1,2,0); shift_cost=F(1,2)
    assert u[0][0]==u[1][1]==4
    # In unmatched lots the recipient receives a noisy private reading about the residual.
    # For balanced residual presence and symmetric error < 1/2, buying iff positive
    # is the strict Bayes rule at an incremental price of 1/2.
    noisy=[]
    for e in (F(0),F(1,10),F(1,4)):
        paid=extra=consumer=F(0)
        for y in (0,1):
            for observed in (0,1):
                w=(e if y!=observed else 1-e)/2
                if observed:
                    paid+=w/2;extra+=w*y;consumer+=w*(y-F(1,2))
        noisy.append(dict(error=str(e),incremental_family=str(paid),recovered=str(extra),
                          incremental_buyer=str(consumer),half_realized=str(extra/2)))
    return dict(regret_cases_without_compensation=count,worst_regret=str(worst),
                worst_prior=list(map(str,witness)) if witness else None,
                manipulation=dict(actual_net_change=str(-shift_cost),cash_net_change=str(c[1]-c[0]-shift_cost)),
                noisy=noisy)
if __name__=='__main__':print(json.dumps(run(),indent=2))
