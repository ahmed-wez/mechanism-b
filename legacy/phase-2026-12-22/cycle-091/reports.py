"""Replay physical service and check bilateral and coordinated withdrawal."""
import json,sys
from pathlib import Path
from fractions import Fraction as F
from math import comb
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-087'))
from conveyance import evaluate,pmf
N=15
def gains():
    laws=[(1,3,0,0),(1,0,0,3)]
    out=[]
    for law in laws:
        amounts=[]
        for cap,believed in enumerate(laws,1):
            schedule=evaluate((0,cap),away=believed)[3]
            amounts.append(sum((local+sum(p*min(b,t) for b,p in pmf(law)))/16 for local,t in schedule.values()))
        out.append(12*(amounts[1]-amounts[0]))
    return out
LOW,HIGH=gains()
def expensive(k,r):
    return 3*max(0,k-r)>2*(N-r)
def surcharge(k,r,claim):
    if not expensive(k,r):return F(0)
    return 1-F(r,k) if claim else F(1)
def check(r):
    margins=[];rebates=[];coalitions=[]; shortfalls=[]
    for k in range(1,N+1):
        truthful=HIGH-surcharge(k,r,True)
        hide=-surcharge(k-1,r,False)
        margins.append(truthful-hide)
        rebates.append(max(0,hide-truthful))
        shortfalls.append(max(0,-truthful))
        # All high buyers may pool money, privately select any number of claimants.
        best=F(0)
        for j in range(k):
            # When the quote is high all reserved units went to claimants.
            saved=(max(0,k-r) if expensive(k,r) else 0)-(max(0,k-r) if expensive(j,r) else 0)
            best=max(best,saved-(k-j)*HIGH)
        coalitions.append(best)
    return dict(r=r,min_unilateral=str(min(margins)),interim_high=str(sum(F(comb(14,k),2**14)*m for k,m in enumerate(margins))),
                max_coalition=str(max(coalitions)),max_interim_lottery_shortfall=str(max(shortfalls)),
                positive_rebates={k+1:str(x) for k,x in enumerate(rebates) if x})
if __name__=='__main__':print(json.dumps(dict(physical=list(map(str,(LOW,HIGH))),reserves=[check(r) for r in range(16)]),indent=2))
