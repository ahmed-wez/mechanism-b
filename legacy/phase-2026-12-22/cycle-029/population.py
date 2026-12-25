"""Physical capacity, actual consent, individual outside options and offspring."""
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
from math import comb,exp
import json
ROOT=Path(__file__).resolve().parent
methods=json.loads((ROOT.parent/'cycle-026/renew.json').read_text())
assay=methods['results']['replacement part']['refused']['worst_cost']
assert assay==3
capital,build,sale,manual=10,4,28,7

@lru_cache(None)
def best(left,budget):
    if left==0 or budget==0:return F(0),0
    choices=[(F(0),0)]
    for quote in range(1,5):
        p=F(quote,4)
        value=-1+p*(sale-assay-quote-manual+best(left-1,budget-1)[0])+(1-p)*best(left,budget-1)[0]
        choices.append((value,quote))
    return max(choices)
def batch(n):
    # Conditional distribution of total prospective approvals to three n
    # informed applications at the low price. Stop when every job is assigned.
    den=2**(3*n)
    unserved=F(sum((n-s)*comb(3*n,s) for s in range(n)),den)
    short=F(sum(comb(3*n,s) for s in range(n)),den)
    # In the price-guaranteed variant, reaching 2n refusals leaves n-s
    # jobs to buy at four. The final low-price contact was a refusal.
    high=sum(F((n-s)*comb(2*n+s-1,s),2**(2*n+s)) for s in range(n))
    return short,unserved,high
def ledger(n,y,attempts,high):
    assert 0<=high<=y<=n and y<=attempts<=3*n
    stock=capital*n
    stock-=attempts+(2+assay)*y+2*high+(n-y)
    assert stock>=0
    floor=stock
    stock+=sale*y+(manual+1)*(n-y)
    children=2*n if y==n else n
    stock-=(capital+build)*children
    assert stock>=0
    return dict(minimum=floor,children=children,free_after_handoff=stock)
def run():
    detailed={}
    total=F(0);overpay=F(0)
    for j in range(10):
        n=2**j
        short,miss,high=batch(n)
        total+=miss/(1-short)
        overpay+=high
        if n<=32:
            pool=best(n,3*n)[0]
            dedicated=n*best(1,3)[0]
            floor=(sale-assay-4-manual)*n-high
            assert pool>=floor and pool>=dedicated
            detailed[n]=dict(miss=float(miss),advance=float(1-short),high_bids=float(high),
                    dedicated_best=float(dedicated),pooled_best=float(pool),
                    guarantee_strategy_gain=float(floor))
    # Remaining n are 1024,2048,...; Chernoff P[short] <= exp(-n/12).
    # The repeat-until-success denominator contributes less than a factor 2.
    tail=4*1024*exp(-1024/12)
    for n in range(1,13):
        for y in range(n+1):
            for tries in (y,3*n):
                for h in (0,y):ledger(n,y,tries,h)
    return dict(levels=detailed,expected_total_missed_prefix=float(total),
                tail_bound=tail,guaranteed_offer_extra_cost_prefix=float(overpay),
                founder_setup=methods['commissioning']['bench_cost']+capital+build,
                worst_full=ledger(4,4,12,4),worst_empty=ledger(4,0,12,0))
if __name__=='__main__':
    results=run();(ROOT/'population.json').write_text(json.dumps(results,indent=2))
    print(results)
