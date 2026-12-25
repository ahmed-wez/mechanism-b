"""Independent affordability audit, matched baselines and a finite renewal contract."""
from study import *
from itertools import permutations
seed=update(initial,'D',1)
@lru_cache(None)
def feasible(s,goal,budget,menu):
    if done(s,goal):return True
    return any(prices[k]<=budget and all(feasible(t,goal,budget-prices[k],menu)
               for y in (0,1) if live(t:=update(s,k,y))) for k in menu)
costs={}
for menu in ['PND','PN','PD','ND','P','N','D']:
    costs[menu]={g:next((b for b in range(46) if feasible(seed,g,b,menu)),None) for g in ('full','mandate')}
assert costs['PND']==dict(full=24,mandate=19)
ledger={}
for mode in ('adaptive','fixed','robust','deferred','no inquiry','reset','cached direct'):
    tallies=Counter()
    for w,m in worlds:
        for h in paths('mandate',w,m):
            for triple in product(range(8),repeat=3):
                wallet=Wallet(80);wallet.pay('setup',8);wallet.pay('compute',6)
                wallet.pay('archived discrepancy',9)
                wallet.pay('transfer or local store',4);wallet.pay('verify or rebuild',4)
                hs=install(pack(h))
                later=mode=='deferred'; none=mode=='no inquiry'
                if not (none or later):
                    for k,y in h[1:]:wallet.pay(k,prices[k])
                candidates=worlds if (later or none) else hs
                answers,truth,n=service(triple,w,m,candidates,mode if mode in ('fixed','robust') else 'adaptive')
                wallet.pay('restorative service measurements',n);wallet.pay('stages',2)
                if later and len(set(answers.values()))>1:
                    for k,y in h[1:]:wallet.pay(k,prices[k])
                    allow=answers[hs[0][1]]
                else:allow=all(answers.values())
                wallet.pay('route',1)
                if allow:wallet.receipt()
                else:wallet.pay('hold',3)
                assert not allow or truth
                tallies['max_expenditure']=max(tallies['max_expenditure'],sum(wallet.out.values()))
                tallies['minimum_opening_for_all']=max(tallies['minimum_opening_for_all'],80-wallet.minimum)
    ledger[mode]=tallies
def pay_research(wallet,h):
    for k,n in [('setup',8),('compute',6)]+[(k,prices[k]) for k,_ in h]+[('transfer',4),('validation',4)]:
        wallet.pay(k,n)
examples={}
for productive in (True,False):
    h=next(paths('mandate',0,1)); hs=install(pack(h));wallet=Wallet(80);pay_research(wallet,h)
    start=wallet.balance
    trajectory=[]
    for j in range(9):
        x=j%8
        t=(x,x^2,x^6) if productive else (x,x^1,x)
        answers,truth,n=service(t,0,1,hs,'adaptive');assert truth==productive
        if wallet.balance<n+6:break
        wallet.pay('measure',n);wallet.pay('process and route',3)
        if all(answers.values()): wallet.receipt()
        else:wallet.pay('hold',3)
        trajectory.append(wallet.balance)
    next_h=max((p for w,m in worlds for p in paths('mandate',w,m)),key=lambda h:sum(prices[k] for k,y in h))
    reserve=22+sum(prices[k] for k,y in next_h)
    earned=wallet.balance-start
    renew=earned>=reserve
    if renew:pay_research(wallet,next_h);assert install(pack(next_h))
    examples[str(productive)]=dict(post_setup=start,balances=trajectory,net_before_renewal=earned,next_reserve=reserve,renewed_from_net=renew,closing=wallet.balance)
print(json.dumps(dict(min_costs=costs,matched_finance=ledger,renewal=examples),indent=2))
