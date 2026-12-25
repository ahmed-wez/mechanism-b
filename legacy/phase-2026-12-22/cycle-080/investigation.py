"""Enumerate actual commissioning and change-of-order decisions under identical resources."""
from fractions import Fraction as F
from itertools import permutations,product
from collections import Counter
from pathlib import Path
import json
from revision import plate,train,acquire

def plans(rows, prior, fees, balance):
    out=[]
    for test in (None,0,1,2):
        cost=0 if test is None else fees[test]
        if cost>balance:continue
        groups=[[0,1,2]] if test is None else [[test],[s for s in range(3) if s!=test]]
        acts=sorted(range(3))
        for actions in product(acts,repeat=len(groups)):
            policy={s:a for g,a in zip(groups,actions) for s in g}
            val=sum(w*rows[policy[s]][s] for s,w in enumerate(prior))-cost
            out.append((val,test,policy))
    return out

def winners(rows,p,c,b):
    plans_=plans(rows,p,c,b);v=max(x[0] for x in plans_)
    return [plan for plan in plans_ if plan[0]==v]

def run():
    r=(0,1,2);rows=train(r);visible=[[4*(u==4) for u in row] for row in rows]
    # A named reservation is placed before any trial; a diagnostic actuates one
    # reference port, measuring whether a temporary parcel reaches the active tray.
    # Independent end-of-service scorer counts primary and secondary deliveries.
    fees=(F(9,8),F(5,4),F(11,8));budget=F(11,8)
    cases=disjoint=low_disjoint=0;best=None
    for x in range(1,15):
        for y in range(1,16-x):
            p=[F(x,16),F(y,16),F(16-x-y,16)]
            h=winners(rows,p,fees,budget);m=winners(visible,p,fees,budget);cases+=1
            def net(plan):
                _,t,act=plan
                return sum(w*rows[act[s]][s] for s,w in enumerate(p))-(fees[t] if t is not None else 0)
            low=(F(1,4),F(1,2),F(3,4))
            low_h={z[1] for z in winners(rows,p,low,max(low))}
            low_m={z[1] for z in winners(visible,p,low,max(low))}
            low_disjoint+=low_h.isdisjoint(low_m)
            regret=h[0][0]-max(net(plan) for plan in m)
            if set(v[1] for v in h).isdisjoint(v[1] for v in m):
                disjoint+=1
                if best is None or regret>best[0]:
                    best=(regret,p,h,m)
    regret,p,h,m=best
    def describe(arr):return [(str(v),t,tuple(act.values()) if t is None else tuple(act[s] for s in range(3))) for v,t,act in arr]
    # Execute optimal inquiries at a fresh installation with relabeled routes.
    def execute(r,rows,p,plan):
        evidence=Counter();point=plan[0];t=plan[1];action=plan[2]
        provisional=max(range(3),key=lambda a:sum(p[s]*rows[a][s] for s in range(3)))
        branches={s==t:action[s] for s in range(3)} if t is not None else {False:action[0]}
        paid=fees[t] if t is not None else 0
        for s,w in enumerate(p):
            stock=1
            if t is not None:
                stock-=1; arrived=int(s==t);stock+=arrived+(1-arrived)
                signal=bool(arrived)
            else:signal=False
            selected=branches[signal]
            assert stock==1 and selected==action[s]
            direct,secondary=plate(r,selected,s)
            evidence['useful']+=w*(direct+secondary)
            evidence['changed reservation']+=w*(selected!=provisional)
        assert evidence['useful']-paid==point
        return {k:str(v) for k,v in evidence.items()}
    transfers=0
    for route in permutations(range(3)):
        U=train(route)
        offsets=acquire(U,(1,2))
        S=[[v+offsets[i] for i,v in enumerate(row)] for row in U]
        target=winners(U,p,fees,budget);cash=winners(S,p,fees,budget)
        assert [z[1:] for z in target]==[z[1:] for z in cash]
        execute(route,U,p,target[0]);transfers+=1
    return dict(priors=cases,lower_fee_disjoint=low_disjoint,disjoint_optimal_inquiries=disjoint,largest_regret_with_disjoint_inquiry=str(regret),
                chosen_prior=list(map(str,p)),beneficiary=describe(h),primary_cash=describe(m),
                actual_service=execute(r,rows,p,h[0]),repaired_installations=transfers)
if __name__=='__main__':print(json.dumps(run(),indent=2))
