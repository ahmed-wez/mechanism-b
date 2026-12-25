"""Exact deterministic finite continuation, conditional on fulfilled orders."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-004'))
from consequence import fresh,D,burden,pairs
prior=json.loads((here.parent/'cycle-006'/'cooperative.json').read_text())
OPEN=prior['B']['cash_after_renewal']
cohort=(3,0,0,1,0,0)
private=(0,0,1,0,0,3)
GRAPHS=fresh()
def service(t,pooled):
    # Public offer, alternating physical networks and unordered depot pairs.
    slot=t//2 if pooled else t
    a,b=pairs[(7*slot+3)%len(pairs)]
    if pooled and t%2:a,b=b,a
    _,d=GRAPHS[slot%len(GRAPHS)]
    old=burden(D[a],cohort)
    i=min((a,b),key=lambda k:burden(d[k],cohort))
    new=burden(d[i],cohort)
    return old,new
@dataclass(frozen=True)
class Market:
    pooled:bool=True
    n:int=96
    deadline:int=64 # private order comes AFTER this many public dates
    bonus:int=8
    substitute:int=80 # one finite second stock on offer
    rent:int=4 # a reusable short-term apparatus with same verified routing rights
    reclaim:int=20
    independent:bool=False
    revoked:bool=False
def private_choice(objective,bonus,available):
    def scores(site):
        harm=burden(D[site],private)-burden(D[5],private)
        pay=bonus*int(site==0)
        return (pay,-harm) if objective=='cash' else (-harm,pay)
    return max((0,5) if available else (5,),key=scores)
def solve(m,objective,copy=False,require_ready=False):
    # Trace includes daily service and optional final private escape.
    def options(loose,installed,supply):
        yield 'wait',loose,installed,supply,0
        if loose and not installed:yield 'bond',loose-1,1,supply,11
        if installed and not loose:yield 'reclaim',1,0,supply,m.reclaim
        if supply and loose<2:
            yield 'buy',loose+1,installed,0,m.substitute
            if not installed:yield 'buy and bond',loose,1,0,m.substitute+11
    @lru_cache(None)
    def dp(t,loose,installed,supply):
        if t==m.n:return (0,())
        best=None
        for op,l,inst,s,cost in options(loose,installed,supply):
            old,new=service(t,m.pooled)
            modes=[('incumbent',0,old,0)]
            if not m.revoked and t%13!=0 and new<old:
                # Beneficiary pays the old stock cost, saves their own labor.
                fee=old+1
                for method,overhead in [('rental',m.rent+1)]+([('cassette',1)] if inst else []):
                    modes.append((method,fee-1-new-overhead,new,overhead))
            for route,net,work,overhead in modes:
                l2,i2,s2=l,inst,s
                # After public service, including on the deadline date, one can
                # restore a bonded fixture or buy a spare before the private order.
                after=[('hold',l2,i2,s2,0)]
                if t+1==m.deadline and i2 and not l2:
                    after.append(('restore',1,0,s2,m.reclaim))
                    if s2:after.append(('spare',1,i2,0,m.substitute))
                for late,ll,ii,ss,late_cost in after:
                    if require_ready and t+1==m.deadline and ll==0:continue
                    event=t+1==m.deadline
                    # A retained cash copy can take the private order without
                    # changing a human body's objective. The order pays only once.
                    site=private_choice('cash' if copy else objective,m.bonus,ll>0) if event else 5
                    gain=int(event and site==0)*m.bonus
                    harm=int(event and site==0)*8
                    future,trace=dp(t+1,ll,ii,ss)
                    if future is None:continue
                    val=net-cost-late_cost+gain+future
                    row=(op,route,late,cost,overhead,late_cost,gain,harm,work,ll,ii,ss)
                    if best is None or val>best[0]:best=(val,(row,)+trace)
        return best or (None,())
    val,trace=dp(0,1,0,1)
    # Finite-stock buyer, separate incumbent and chronological founder account.
    cash=OPEN-6-20*copy;low=cash;buyer=33*m.n;total_work=0
    for t,row in enumerate(trace):
        op,route,late,fee,overhead,late_cost,gain,harm,work,ll,ii,ss=row
        cash-=fee;low=min(low,cash)
        old,_=service(t,m.pooled)
        if route!='incumbent':
            cash-=33+overhead;low=min(low,cash)
            cash+=32-work+old+1
        buyer-=old+1;assert buyer>=0
        cash-=late_cost;low=min(low,cash);cash+=gain
        total_work+=work
    cash+=copy*29
    independent_site=private_choice('cash' if copy else objective,1,m.independent)
    cash+=int(independent_site==0)
    assert cash==OPEN-6+9*copy+val+int(independent_site==0) and low>=0
    return dict(terminal=cash,low=low,founder_net=cash-OPEN,work=total_work,
                incumbent=sum(service(t,m.pooled)[0] for t in range(m.n)),private_excess=sum(r[7] for r in trace)+8*(independent_site==0),
                private_gain=sum(r[6] for r in trace)+int(independent_site==0),
                ready_at_deadline=trace[m.deadline-1][9]>0,history=trace)
if __name__=='__main__':
    out={}
    for tag,market in [('base',Market()),('small_bonus',Market(bonus=1)),('cheap_spare',Market(substitute=2)),
           ('cheap_reclaim',Market(reclaim=2)),('free_rental',Market(rent=0)),('independent',Market(independent=True)),
           ('withdrawn',Market(revoked=True)),('late',Market(deadline=96))]:
        out[tag]={}
        for obj,copy,ready in product(('cash','burden'),(False,True),(False,True)):
            out[tag][f'{obj}_{int(copy)}_{int(ready)}']=solve(market,obj,copy,ready)
        x=out[tag]
        print(tag,[(k,x[k]['terminal'],x[k]['private_excess'],x[k]['ready_at_deadline']) for k in ('cash_0_0','cash_0_1','burden_0_0','cash_1_0','burden_1_0')])
    (here/'results.json').write_text(json.dumps(out,separators=(',',':')))
