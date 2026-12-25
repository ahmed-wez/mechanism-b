"""Exact frontier of adaptive experiment trees. Each vertex retains an executable policy."""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from revision import worlds,costs

@dataclass(frozen=True)
class Plan:
    sales:F
    gain:F
    cost:F
    tree:tuple
    @property
    def net(self):return self.gain-self.cost

def upper(plans):
    by_q={}
    for p in plans:
        if p.sales not in by_q or (p.net,-p.cost)>(by_q[p.sales].net,-by_q[p.sales].cost):
            by_q[p.sales]=p
    hull=[]
    for p in sorted(by_q.values(),key=lambda p:p.sales):
        while len(hull)>=2:
            a,b=hull[-2:]
            if (b.net-a.net)*(p.sales-b.sales)>(p.net-b.net)*(b.sales-a.sales):break
            hull.pop()
        hull.append(p)
    return tuple(hull)

@lru_cache(None)
def plans(cases,depth,loaded):
    options=[Plan(F(0),F(0),F(0),('stop',))]
    for plug in range(4):
        gain=F(sum(v for t,v in cases if t==plug),len(cases))
        options.append(Plan(F(1),gain,F(0),('revise',plug)))
    tests=[]
    if depth<2:tests.append(('geometry',F(1 if depth==0 else 2,8),depth+1,loaded))
    if not loaded:tests.append(('load',F(1,4),depth,True))
    for name,fee,d,l in tests:
        groups={}
        for t,v in cases:
            result=v if name=='load' else (t>>(1-depth))%2
            groups.setdefault(result,[]).append((t,v))
        keys=sorted(groups)
        for kids in product(*(plans(tuple(groups[z]),d,l) for z in keys)):
            weights=[F(len(groups[z]),len(cases)) for z in keys]
            def mix(attr):return sum(w*getattr(k,attr) for w,k in zip(weights,kids))
            tree=(name,tuple((z,k.tree) for z,k in zip(keys,kids)))
            options.append(Plan(mix('sales'),mix('gain'),fee+mix('cost'),tree))
    return upper(options)
def replay(tree,t,v,depth=0):
    action=tree[0]
    if action=='stop':return 0,0,0
    if action=='revise':return 1,v*(tree[1]==t),0
    geometry=action=='geometry'
    obs=(t>>(1-depth))%2 if geometry else v
    q,g,c=replay(dict(tree[1])[obs],t,v,depth+geometry)
    return q,g,c+(F(1 if depth==0 else 2,8) if geometry else F(1,4))
def run():
    hull=plans(worlds,0,False)
    for plan in hull:
        events=[replay(plan.tree,t,v) for t,v in worlds]
        assert tuple(F(sum(x),8) for x in zip(*events))==(plan.sales,plan.gain,plan.cost)
    prices={F(0),F(6),*map(F,costs)}
    prices.update((b.net-a.net)/(b.sales-a.sales) for a,b in zip(hull,hull[1:]))
    def response(p,k):
        b=max(hull,key=lambda b:(b.net-p*b.sales,(p-k)*b.sales,-b.cost))
        return dict(strike=p,buyer=b.net-p*b.sales,founder=(p-k)*b.sales,
                    total=b.net-k*b.sales,sales=b.sales,physical=b.gain,lab=b.cost,tree=b.tree)
    rows=[]
    for k in costs:
        spot=max((response(p,k) for p in prices if p>=0),key=lambda r:(r['founder'],r['buyer']))
        at_cost=response(F(k),k)
        assert at_cost['total']==max(b.net-k*b.sales for b in hull)
        rows.append(dict(k=k,spot=spot,at_cost=at_cost))
    def avg(lab,key):return sum(r[lab][key] for r in rows)/4
    ordered=sorted(p for p in prices if p>=0)
    mids=[(p+q)/2 for p,q in zip(ordered,ordered[1:])]
    fixed=max((sum(response(p,k)['total'] for k in costs)/4,p) for p in ordered+mids)
    return dict(rows=rows,summary=dict(spot_cash=avg('spot','founder'),spot_buyer=avg('spot','buyer'),
        spot_total=avg('spot','total'),delegated_total=avg('at_cost','total'),
        fee_cap=avg('at_cost','buyer')-avg('spot','buyer'),best_fixed=fixed),frontier_vertices=len(hull))
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
