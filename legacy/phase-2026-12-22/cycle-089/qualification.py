"""Identify the consequential response threshold from real market decisions."""
import json
from math import comb
from fractions import Fraction as F
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-088'))
from market import signals

def states(m):
    return [(k,p,h,3*(h+F(15-m,2))-30) for k,(p,h) in enumerate(signals(m,False))]
def returns(m,fee):
    loss=outside=rent=chance=F(0)
    for _,p,h,d in states(m):
        if d>fee:
            chance+=p;loss+=p*(h+F(15-m,2))/15
            outside+=p/2;rent+=p*(d-fee)
    return dict(welfare=F(m,15*32)-loss,outsider_loss=outside if m<15 else None,rent=rent,high=chance)
def fmt(row):return {k:str(v) if v is not None else None for k,v in row.items()}
def partition(cap):
    return sorted({F(0)}|{d for m in range(cap+1) for k,p,h,d in states(m) if d>0})
def run():
    cuts=partition(15)
    flips=[f for i,f in enumerate(cuts) if i and (returns(15,cuts[i-1])['welfare']<0)!=(returns(15,f)['welfare']<0)]
    assert flips==[F(3,5)]
    f=flips[0]
    probes=[]
    for m in range(16):
        for k,p,h,d in states(m):
            if d==f:probes.append(dict(m=m,k=k,probability=str(p),expected_groups=str(1/p),expected_reads=str(m/p)))
    low=f-F(1,100);high=f
    assert all((d>low)==(d>high) for m in range(7) for k,p,h,d in states(m))
    # Derive sharp welfare ranges from every possible noise-free transcript at <=6.
    matching=[v for v in cuts if all((d>v)==(d>high) for m in range(7) for k,p,h,d in states(m))]
    return dict(boundary=str(f),probes=probes,matched_min_fee=str(min(matching)),matched_cell_end=str(min(v for v in partition(6) if v>high)),
                examples={str(v):{str(m):fmt(returns(m,v)) for m in (7,14,15)} for v in (low,high)},
                welfare_bounds=[str(fn(returns(15,v)['welfare'] for v in matching)) for fn in [min,max]])
if __name__=='__main__':print(json.dumps(run(),indent=2))
