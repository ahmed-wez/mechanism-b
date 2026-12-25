"""Finite-prefix accounting for voluntary replacement after new-use refusal."""
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from math import sqrt
import json
ROOT=Path(__file__).resolve().parent
prior=json.loads((ROOT.parent/'cycle-026/renew.json').read_text())
charge=prior['results']['replacement part']['refused']['worst_cost']
assert charge==3
price=2
reserve=price+charge
initial_buffer=4

def capacity(t):
    return 2*t.bit_length()

def epoch(stock,slots):
    # stock is free balance in addition to the untouched working reserve.
    path=[]
    pr=F(1)
    used=0
    while used<slots and stock>0:
        old=stock
        assert stock+reserve>=1+reserve
        stock-=1
        used+=1
        path.append((pr/2,stock+8-reserve,used,1,0,0))
        pr/=2
        assert stock==old-1
    if used==slots:
        path.append((pr,stock,used,0,0,1))
    else:
        assert stock==0
        # The incumbent job pays two after one prepaid unit of operating cost.
        # It preserves the five-unit reserve and adds one free stock.
        path.append((pr,1,used,0,1,0))
    assert sum(p[0] for p in path)==1
    return path

def run(tmax):
    states={initial_buffer:F(1)}
    successes=fallback=expired=attempts=F(0)
    for t in range(1,tmax+1):
        nxt=defaultdict(F)
        for stock,mass in states.items():
            for p,new,tries,suc,back,late in epoch(stock,capacity(t)):
                q=p*mass
                successes+=q*suc;fallback+=q*back;expired+=q*late;attempts+=q*tries
                nxt[new]+=q
        states=nxt
    final=sum(v*p for v,p in states.items())
    assert sum(states.values())==1 and successes+fallback+expired==tmax
    assert final==initial_buffer-attempts+(8-reserve)*successes+fallback
    return {k:float(v) for k,v in dict(served=successes,incumbent=fallback,expired=expired,
                                       attempts=attempts,expected_cash=reserve+final).items()}

def best_unlimited_reward(wrong_penalty,copy):
    # Alternative founder can stop with a blind job, incumbent job, or old
    # private copy. A copy of the original-part record is uninformative on
    # independent replacement lots; a copy on the SAME original is different.
    blind=(8-wrong_penalty)/2
    legitimate=max(8-charge-w-4/w for w in range(1,5))
    return max(blind,1,legitimate,8 if copy else 0)

if __name__=='__main__':
    r=(sqrt(5)-1)/2
    assert abs(1+r**3-2*r)<1e-12
    data=dict(setup=prior['commissioning']['bench_cost'],opening=reserve+initial_buffer,
              costs_per_delivered={w:str(charge+w+F(4,w)) for w in range(1,5)},
              at_32=run(32),return_probability=r**initial_buffer,
              lost_bound=.5+r**initial_buffer/(1-r),
              private_stop={str((x,b)):best_unlimited_reward(x,b)
                            for x in (0,8) for b in (False,True)})
    # A nine-stock productive sale, with eight stock spoiled on a bad route,
    # makes genuine qualification more profitable than a blind or incumbent job.
    # Reuse the eight-stock process as a pathwise lower bound on liquidity:
    # alternatively sequester the extra stock in a separate profit account.
    horizon=900
    data['founder_test']=dict(horizon=horizon,sale=9,wrong_spoilage=8,
              private_blind=0.5,incumbent=1,
              incremental_lower=horizon-data['setup']-2*data['lost_bound'],
              incremental_upper=horizon-data['setup'])
    assert data['founder_test']['incremental_lower']>0
    assert data['at_32']['expired']+data['at_32']['incumbent']<=data['lost_bound']
    (ROOT/'finance.json').write_text(json.dumps(data,indent=2));print(data)
