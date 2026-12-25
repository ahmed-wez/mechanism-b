"""Costed consecutive fresh cohorts. Fees are paid before reads, with no unsecured liability."""
from functools import lru_cache
from collections import defaultdict
from fractions import Fraction as F
import json
from exchange import H,tests,utility
from options import E
from replay import run as replay
@lru_cache(None)
def late_peak(rows,slots):
    best=utility(rows)[0]
    if slots:
        for op,x,y,p in tests(rows):best=min(best,1+max(late_peak(x,slots-1),late_peak(y,slots-1)))
    return best
@lru_cache(None)
def peak(rows):
    opts=[]
    if utility(rows)[1]==F(3,4):opts.append(late_peak(rows,2))
    for op,x,y,p in tests(rows):opts.append(E+max(peak(x),peak(y)))
    return min(opts)
def cash(dist,price,reserve,h):
    # All outlays are positive and the full fixed service price arrives upfront.
    wallets={reserve:F(1)}
    for _ in range(h):
        next_=defaultdict(F)
        for w,m in wallets.items():
            for c,p in dist:
                if w+price>=c:next_[w+price-c]+=m*p
        wallets=next_
    return sum(wallets.values())
def run():
    d=replay()['public']['stable_cost_distribution']
    dist=[(F(k),F(v,12)) for k,v in d.items()]
    price=16-F(1,32)
    runs=[dict(reserve=r,cohorts=h,completion=cash(dist,price,r,h))
          for r in (F(0),F(2)) for h in (1,4,12)]
    return dict(least_full_worst_cost=peak(H),price=price,mean_margin=price-sum(k*p for k,p in dist),
                fixed_price_runs=runs,cost_reimbursement_deposit=max(k for k,p in dist))
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
