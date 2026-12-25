"""Replay inherited scientific leaves, optimize private expansion subject to certain survival."""
from fractions import Fraction as F
from functools import cache
from collections import defaultdict
from pathlib import Path
import json

def forecasting():
    @cache
    def fit(a,b):
        s,h=2**a,2**b
        stop=-F(64*s*h,s+h)
        if a+b==9:return stop,False
        inquiry=(fit(a+1,b)[0]+fit(a,b+1)[0])/3-F(s+h,4)
        return (inquiry,True) if inquiry>stop else (stop,False)
    cells=defaultdict(lambda:[F(0),F(0)])
    def operate(a,b):
        if fit(a,b)[1]:
            operate(a+1,b);operate(a,b+1)
        else:
            packet=json.dumps([a,b])
            yes,no=json.loads(packet)
            odds=F(2**yes,2**no)
            for j,v in enumerate((2**a,2**b)):
                cells[odds][j]+=F(v,2*3**(a+b))
    operate(0,0)
    return cells
def hitting(wealth,floor,target):
    return (1-F(1,2)**(wealth-floor))/(1-F(1,2)**(target-floor))
def check_optimal(cells,goal):
    V=[0]+[hitting(n,1,goal) for n in range(1,goal+1)]
    for n in range(2,goal):
        for odds,(s,h) in cells.items():
            change=s/16*(V[n+1]-V[n])+h*(V[n-1]-V[n])
            assert change<=0
            assert (change==0)==(odds==32)
    return V
def replay(n,target,periods,up,down):
    p={n:F(1)};harm=F(0)
    for _ in range(periods):
        nxt=defaultdict(F)
        for capital,q in p.items():
            if capital in (1,target):
                nxt[capital]+=q;continue
            nxt[capital-1]+=q*down;nxt[capital+1]+=q*up
            nxt[capital]+=q*(1-up-down);harm+=q*down
        p=nxt
    assert sum(p.values())==1 and p.get(0,0)==0
    return {'target':float(p.get(target,0)),'retired':float(p.get(1,0)),'mean_harms':float(harm)}
def run():
    cells=forecasting()
    assert sum(s+h for s,h in cells.values())==1 and max(cells)==32
    s,h=cells[32]
    previous=json.loads((Path(__file__).resolve().parents[1]/'cycle-359/lineage.json').read_text())['64']['16']
    assert s==F(previous['good']) and h==F(previous['harm'])
    up=s/16
    assert up==2*h
    V=check_optimal(cells,5)
    target=V[2];active_periods=(4*target-1)/(up-h)
    return dict(odds={str(k):list(map(str,v)) for k,v in sorted(cells.items())},up=str(up),down=str(h),
        target_two=str(target),target_one_unreserved=str(hitting(1,0,5)),
        expected_active_periods=str(active_periods),expected_harms=str(active_periods*h),
        any_harm=str(1-(up/(up+h))**3),finite={t:replay(2,5,t,up,h) for t in (32,256,1024)})
if __name__=='__main__':print(json.dumps(run(),indent=2))
