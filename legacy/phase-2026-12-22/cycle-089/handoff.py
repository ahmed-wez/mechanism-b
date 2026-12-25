"""Acquire a threshold observation on a simulated field bench, then transfer its identified interval."""
from fractions import Fraction as F
from qualification import signals
import json,random
def welfare(n,f):
    return F(1,32)-sum(p*h/n for p,h in signals(n,False) if 3*h-2*n>f)
def boundary(n):
    cuts=sorted({F(0)}|{3*h-2*n for p,h in signals(n,False) if 3*h>2*n})
    return next(f for f in cuts if welfare(n,f)>=0)
def recipe(n):
    cut=boundary(n)
    for m in range(n+1):
        for k,(p,h) in enumerate(signals(m,False)):
            if 3*(h+F(n-m,2))-2*n==cut:return m,k
    raise AssertionError
class Bench:
    def __init__(self,f,seed):self.f=f;self.rng=random.Random(seed)
    def observe(self,n,m):
        k=sum(self.rng.randrange(8)<3 for _ in range(m))
        h=k+F(m-k,5)+F(n-m,2)
        return k,3*h-2*n,3 if 3*h-2*n>self.f else 2
def follow(bench,n,interval,max_groups):
    cut=boundary(n);lo,hi=interval
    m,k=recipe(n)
    shots=[]
    while lo<cut and (hi is None or hi>cut) and len(shots)<max_groups:
        record,d,price=bench.observe(n,m)
        shots.append((record,str(d),price))
        if price==3:hi=min(d,hi) if hi is not None else d
        else:lo=max(lo,d)
    decision='qualify' if lo>=cut else 'decline' if hi is not None and hi<=cut else 'unresolved'
    return (lo,hi),dict(n=n,decision=decision,enrollment=m,records=shots)
def run():
    result=[]
    for fee in [F(1,10),F(59,100),F(3,5),F(1)]:
        bench=Bench(fee,231)
        interval=(F(0),None)
        for n in (15,17):
            interval,row=follow(bench,n,interval,256)
            if row['decision']!='unresolved':
                assert (row['decision']=='qualify')==(welfare(n,fee)>=0)
            result.append(dict(fee=str(fee),**row))
    return result
if __name__=='__main__':print(json.dumps(run(),indent=2))
