"""Synthesize least funded menus on observable, freely disposable receipts."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json


@dataclass(frozen=True)
class Run:
    label: str
    receipt: tuple
    margin: int
    delivered: int
    extra_harm: int


def press(setting, route, witness):
    # One batch, two grades of generic scrap. A spent physical tab enters the
    # supplier's collection tray only if the batch traverses its installed press.
    nodes = ['feed']
    if route != 'early':
        nodes.append('stage')
    if route in ('serve','parallel'):
        nodes.append('holder')
    nodes.append('exit')
    served = int('holder' in nodes)
    harm = int(route == 'parallel')
    grade = setting if served else 1-setting
    generic = (2*(1-grade),2*grade)
    # The other branch in 'parallel' gives one private unit without a return.
    receipt = generic + ((int(witness in nodes),) if witness else ())
    return Run(route, receipt, -2*served+harm, served, harm)


def menu(groups, gap=1):
    # Every payment may be triggered by a subvector actually tendered.
    # Work with maximal achievable reward; it must be coordinatewise monotone.
    offers = {a.receipt for rows in groups for a in rows}
    zeros = (0,)*len(next(iter(offers)))
    offers.add(zeros)
    edges = [(u,v,0) for u in offers for v in offers if u!=v and
             all(x<=y for x,y in zip(u,v))]
    for rows in groups:
        target=rows[0]
        for other in rows[1:]+[Run('decline',zeros,0,0,0)]:
            edges.append((other.receipt,target.receipt,other.margin-target.margin+gap))
    pay = dict.fromkeys(offers,0)
    for _ in range(len(offers)):
        changed=False
        for u,v,w in edges:
            if pay[v]<pay[u]+w:
                pay[v]=pay[u]+w
                changed=True
        if not changed:
            if pay[zeros] != 0:
                return None
            return {'reserve':max(pay.values()),'payments':{str(k):v for k,v in sorted(pay.items())}}
    return None


def study(witness, routes):
    return menu([[press(s,r,witness) for r in routes] for s in (0,1)])


if __name__=='__main__':
    positions=(None,'feed','stage','holder')
    scenarios={'early':['serve','early'],'late':['serve','early','late'],
               'copy':['serve','early','late','parallel']}
    out={key:{str(w):study(w,routes) for w in positions} for key,routes in scenarios.items()}
    assert out['early']['stage']['reserve']==3
    assert out['late']['stage'] is None and out['late']['holder']['reserve']==3
    assert all(value is None for value in out['copy'].values())
    # Independent brute force on offers for the successful menu up to reserve 3.
    rows=[[press(s,r,'holder') for r in scenarios['late']] for s in (0,1)]
    offers=sorted({a.receipt for group in rows for a in group})
    feasible=[]
    for amounts in product(range(4),repeat=len(offers)):
        def cash(a):
            redeem=max([0]+[p for v,p in zip(offers,amounts) if all(x<=y for x,y in zip(v,a.receipt))])
            return redeem+a.margin
        if all(cash(g[0])>=1+max([0]+[cash(a) for a in g[1:]]) for g in rows):
            feasible.append(max(amounts))
    assert feasible and min(feasible)==3
    out['independent_check']={'menus':4**len(offers),'feasible':len(feasible),'min_reserve':min(feasible)}
    print(json.dumps(out,indent=2))
