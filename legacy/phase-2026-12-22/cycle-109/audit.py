"""Independent score and perfect-observation checks on the paired replay."""
import json
from itertools import combinations
from fractions import Fraction as F
from routing import data, run

def audit():
    rows=data()
    valid=[r for r in rows if 2001<=r[0]<=2015 and not r[-1]]
    pair=next((a,b) for a,b in combinations(valid,2) if a[1:3]==b[1:3] and (a[3]==0)!=(b[3]==0))
    test=[r for r in rows if r[0]>=2016]
    def frontier(rows):
        mild=sum(1<=f<3 for _,_,_,f,_ in rows)
        safe=sum(1 if f==0 else 3*int(f>=3) for _,_,_,f,_ in rows)
        return [dict(allowed_exposures=h,best_cash=safe+min(h,mild)) for h in range(mild+1)]
    policies=run()
    winners=[]
    for w in (0,4):
        pool=[r for r in policies if r['weight']==w and r['value']==3]
        best=max(F(r['validation']['cash_less_modeled_loss']) for r in pool)
        winners.append(dict(weight=w,validation_score=str(best),
                     menus=[r['menu'] for r in pool if F(r['validation']['cash_less_modeled_loss'])==best]))
    return dict(collision=pair,validation_selection=winners,perfect=frontier(test),
                excluding_estimated=frontier([r for r in test if not r[-1]]))
if __name__=='__main__':print(json.dumps(audit(),indent=2,default=str))
