"""Exact two-stage production and information design. Currency in half units."""
from functools import lru_cache
from itertools import product
from collections import defaultdict
import json

N=4
sites=tuple(range(N))
worlds=tuple(range(1<<N))
matchings=(((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)))
solvent=0b0011

def partitions(ids,paired):
    if not ids:
        yield ()
        return
    for group in [(ids[0],)]+([(ids[0],x) for x in ids[1:]] if paired else []):
        for rest in partitions(tuple(i for i in ids if i not in group),paired):
            yield (group,)+rest

def plans(paired):
    actions=set()
    for grouping in partitions(sites,paired):
        choices=[[((),0,0)]+[(g,q,p) for q in range(1,len(g)+1) for p in (0,6)]
                 for g in grouping]
        for config in product(*choices):
            actions.add(tuple(x for x in config if x[0]))
    return sorted(actions)

def evaluate(action,w):
    draws=[]; fee=0; cost=0
    for group,capacity,price in action:
        eligible=w & (solvent if price else 15)
        draws.append(min(capacity,sum(eligible>>i&1 for i in group)))
        cost+=1+2*capacity
        fee+=price*draws[-1]
    return cost,fee,tuple(draws)

A=[plans(True),plans(False)]
records={a:tuple(evaluate(a,w) for w in worlds) for a in A[0]}

def optimize(goal,channel,initial,allow_pair=True):
    @lru_cache(None)
    def solve(t,ws,balance):
        best=None
        for a in A[0 if t==0 and allow_pair else 1]:
            cost=records[a][0][0]
            if cost>balance:
                continue
            cash=service=0
            branches=defaultdict(list)
            for w in ws:
                _,fee,draws=records[a][w]
                cash+=fee-cost
                service+=sum(draws)
                if not t:
                    obs=draws if channel=='depots' else ()
                    branches[fee,obs].append(w)
            for (fee,_),sub in branches.items():
                _,subcash,subservice,_=solve(1,tuple(sub),balance-cost+fee)
                cash+=subcash
                service+=subservice
            # Sponsor-free planner counts cash plus a specified extra value
            # per useful delivery. Fees are transfers to this founder.
            score=cash+(8 if goal=='care' else 0)*service
            rank=(score,service,cash)
            if best is None or rank>best[0]:
                best=(rank,cash,service,a)
        return best
    _,cash,service,a=solve(0,worlds,initial)
    return dict(cash_net=cash/32,useful=service/16,misses=4-service/16,first=a,
                opening_spend=records[a][0][0]/2,states=solve.cache_info().currsize)

def candidates(obs):
    return [w for w in worlds if all(tuple(sum(w>>i&1 for i in pair) for pair in m)==v
                                     for m,v in obs)]

def learn(w):
    obs=[]
    while True:
        live=candidates(obs)
        if len(live)==1:return obs
        def partition(m):
            bins=defaultdict(int)
            for x in live: bins[tuple(sum(x>>i&1 for i in p) for p in m)]+=1
            return max(bins.values())
        m=min(matchings,key=partition)
        assert partition(m)<len(live)
        # Free reserve for both possible recipients: inventories are counted
        # only after the full round of ordinary deliveries.
        obs.append((m,tuple(sum(w>>i&1 for i in p) for p in m)))

def main():
    rows=[dict(planner=g,signal=s,opening=b/2,pairs=p,**optimize(g,s,b,p))
          for g,s,b,p in product(('cash','care'),('depots','cash_only'),(6,12),(True,False))]
    traces=[learn(w) for w in worlds]
    assert all(candidates(t)==[w] for w,t in enumerate(traces))
    return dict(action_counts=list(map(len,A)),results=rows,full_reserve_traces=traces)

if __name__=='__main__':
    print(json.dumps(main(),indent=2))
