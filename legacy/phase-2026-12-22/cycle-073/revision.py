"""Exact menu optimization with private costly downstream discovery and one real machine slot."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from functools import lru_cache
import json

# Alternative plug type carries two independent features. Each true match has
# a measured performance gain of 2 or 6; mismatch leaves the default unchanged.
worlds = tuple(product(range(4), (2, 6)))
costs = (0, 1, 3, 5)
fees = {'none': Q(0), 'one probe': Q(1, 8), 'two probes': Q(3, 8),
        'load test': Q(1, 4), 'two probes and load': Q(5, 8)}
def obs(method, tag, gain):
    if method == 'none': return ()
    if method == 'one probe': return (tag // 2,)
    if method == 'two probes': return (tag,)
    if method == 'load test': return (gain,)
    return tag,gain

def parts(method):
    groups = defaultdict(list)
    for tag,gain in worlds: groups[obs(method,tag,gain)].append((tag,gain))
    for group in groups.values():
        best = max(sum(v for t,v in group if t==target) for target in range(4))
        yield Q(len(group),len(worlds)), Q(best,len(group))

def choices(price, resource):
    for m,fee in fees.items():
        # Include refusal or exercise at equality, with full menu tie-breaking.
        groups = list(parts(m))
        tied = [i for i,(_,v) in enumerate(groups) if v==price]
        for flags in product((0,1),repeat=len(tied)):
            take = {i for i,b in zip(tied,flags) if b}
            active=[(p,v) for i,(p,v) in enumerate(groups) if v>price or i in take]
            sales=sum((p for p,v in active),Q(0))
            gain=sum((p*v for p,v in active),Q(0))
            buyer=gain-fee-price*sales
            seller=(price-resource)*sales
            yield buyer,seller,m,sales,gain,fee

@lru_cache(None)
def answer(price,resource):
    # Choose a buyer-optimal response favorable to the vendor; tertiary ties save research cost.
    return max(choices(price,resource),key=lambda x:(x[0],x[1],-x[5],x[3]))

def critical_prices():
    # On each segment every method's indirect utility is affine, seller profit
    # on each demand branch increases with price. Include every menu crossing.
    knots=sorted({Q(0),Q(6)}|{v for m in fees for _,v in parts(m)})
    prices=set(knots)
    for lo,hi in zip(knots,knots[1:]):
        curves=[]
        for m,fee in fees.items():
            group=[(w,v) for w,v in parts(m) if v>(lo+hi)/2]
            curves.append((sum((w*v for w,v in group),-fee),sum((w for w,v in group),Q(0))))
        for (a,b),(c,d) in combinations(curves,2):
            if b!=d and lo<(a-c)/(b-d)<hi:prices.add((a-c)/(b-d))
    return sorted(prices)

def study():
    rows=[]
    for k in costs:
        price=max(critical_prices(),key=lambda p:(answer(p,k)[1],answer(p,k)[0],-p))
        def summary(p):
            u,r,m,q,g,f=answer(p,k)
            return dict(price=p,method=m,exercise=q,physical_gain=g,research_cost=f,buyer=u,founder=r,total=u+r)
        rows.append(dict(cost=k,spot=summary(price),delegated=summary(Q(k))))
    def avg(col,key):return sum(row[col][key] for row in rows)/len(rows)
    premium=avg('delegated','buyer')-avg('spot','buyer')
    gain=avg('delegated','total')-avg('spot','total')
    # Best fixed strike per slot selected before knowing cost; ex ante fee can split surplus.
    def fixed(p):return sum(sum(answer(p,k)[:2]) for k in costs)/len(costs)
    # The total is constant within each open segment; evaluate interior ties as well.
    points=critical_prices()
    strike=max(points+[(a+b)/2 for a,b in zip(points,points[1:])],key=fixed)
    return dict(rows=rows,maximum_upfront_fee=premium,founder_net_advantage_at_max_fee=gain,
                spot_founder=avg('spot','founder'),spot_buyer=avg('spot','buyer'),
                spot_total=avg('spot','total'),delegated_total=avg('delegated','total'),
                best_fixed_strike=strike,best_fixed_total=fixed(strike))
if __name__=='__main__':print(json.dumps(study(),indent=2,default=str))
