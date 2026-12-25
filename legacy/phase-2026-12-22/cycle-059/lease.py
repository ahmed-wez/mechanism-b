"""A cohort's optimal service, labor and exit given a two-day capital lease."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json

jobs=[('idle',0,0,0),('spot',0,9,0),('invoice',2,0,13)] # quarter-units
probs=[F(1,4),F(1,2),F(1,4)]
def cohort(capital,weight,allow_sale=False,favor_service=True):
    def order(row):
        return row[0],row[1] if favor_service else -row[1]
    @lru_cache(None)
    def act(day,B,owed):
        options=[]
        for name,material,spot,invoice in jobs:
            for route in range(3): # none, single unit, replenish after a draw
                traces=[]
                for demand in range(3):
                    filled=min(demand,route)
                    cost=material+(6 if route else 0)+(4 if route==2 and demand else 0)
                    if B<cost:break
                    cash=B-cost+spot
                    if day==1:
                        cash+=owed+invoice
                        if cash<capital:break
                        money=F(cash-capital,4)
                        traces.append((money+weight*filled,F(filled),money))
                    else:
                        # Optional first-invoice sale on a quarter-face grid,
                        # at par here. Main comparison uses no factoring.
                        sells=range(invoice+1) if allow_sale else (0,)
                        feasible=[act(1,cash+x,invoice-x) for x in sells]
                        feasible=[r for r in feasible if r is not None]
                        if not feasible:break
                        u,s,m=max(feasible,key=order)
                        traces.append((u+weight*filled,s+filled,m))
                if len(traces)==3:
                    options.append(tuple(sum(p*r[i] for p,r in zip(probs,traces)) for i in range(3)))
        return max(options,key=order,default=None)
    return act(0,capital,0)

if __name__=='__main__':
    rows=[]
    for w in (2,3,4,5,6):
        for factor in (False,True):
            inside=cohort(13,w,factor)
            outside=cohort(0,w,factor)
            low=cohort(13,w,factor,favor_service=False)
            rows.append(dict(minimum_optimal_lease_service=str(low[1]),weight=w,factoring_at_par=factor,lease=list(map(str,inside)),
                             independent=list(map(str,outside)),join=inside[0]>outside[0]))
    print(json.dumps(rows,indent=2))
