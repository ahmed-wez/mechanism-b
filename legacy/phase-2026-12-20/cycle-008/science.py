"""Resource-counting metrology, contrast synthesis, and delegated service."""
from itertools import product,combinations
from pathlib import Path
from collections import Counter
from functools import lru_cache
import json
root=Path(__file__).resolve().parent
class Ledger:
    def __init__(self,n):self.cash=n;self.minimum=n;self.events=Counter();self.work=0
    def pay(self,k,n):
        if n>self.cash:raise ValueError((k,n,self.cash))
        self.cash-=n;self.minimum=min(self.cash,self.minimum);self.events[k]+=n
    def credit(self,k,n):self.cash+=n;self.events[k]-=n

def modes(level):
    return [(s,d,k) for s,d,k in product(range(2),repeat=3) if level==2 or k==0]
def features(cell,level):
    s,d,k=cell
    return [s,d] if level==1 else [s,d,k,s*d,s*k,d*k]
def read(ledger,cell,level,coeff,steps,linked=0,bench=False):
    s,d,k=cell
    ledger.pay('experimental stocks and handling',65)
    primary=secondary=32
    background=1+sum(a*b for a,b in zip(features(cell,level),coeff))+linked*s*d*(1-k)
    primary-=background
    secondary-=1+sum(a*b for a,b in zip(features(cell,level),reversed(coeff)))+linked*d*(1-s*(1-k))
    for _ in range(d*steps):
        if s and not k:primary-=1
        else:secondary-=1
    assert min(primary,secondary)>=0
    if not bench:ledger.work+=d*steps
    # The reading is inferred from primary residual, not the task label.
    ledger.credit('recover experimental stocks',primary+secondary)
    return 32-primary
def bench(ledger,level):
    cells=modes(level);n=len(features(cells[0],level))
    rows=[]
    for setting in range(-1,n+1):
        coeff=[int(j==setting) for j in range(n)]
        rows.append([read(ledger,c,level,coeff,int(setting==n),bench=True) for c in cells])
    base=rows[0]
    return [[b-a for a,b in zip(base,row)] for row in rows[1:]]
def valid(program,rows):
    sums=[sum(r[i]*w for i,w in program) for r in [[1]*len(rows[0])]+list(rows)]
    return sums==[0]*(len(sums)-1)+[1]
@lru_cache(None)
def synthesize(rows,allowed):
    for size in range(1,len(allowed)+1):
        for seq in combinations(allowed,size):
            for weights in product((-1,1),repeat=size):
                p=tuple(zip(seq,weights))
                if valid(p,rows):return p
    return None
def develop(ledger,level,image):
    rows=tuple(map(tuple,bench(ledger,level)))
    candidates=modes(level); inherited=None
    if image is not None:
        obj=json.loads(image)
        inherited=tuple((candidates.index(tuple(c)),w) for c,w in obj['arms'])
    if inherited and valid(inherited,rows):p=inherited;state='retained'
    else:
        basic=tuple(i for i,c in enumerate(candidates) if c[2]==0)
        p=synthesize(rows,basic)
        if p:state='compiled'
        else:
            ledger.pay('prepare independent routing control',4)
            p=synthesize(rows,tuple(range(len(candidates))));state='expanded'
    assert p
    ledger.pay('compute store install method',5)
    return json.dumps({'arms':[(candidates[i],w) for i,w in p],'scope':'matched cohorts, validated nuisance span, one faulty contrast per target'}),state

def estimate(ledger,image,level,q,fault=False,linked=0):
    doc=json.loads(image);coeff=[1]*len(features((0,0,0),level))
    def measure():
        return sum(w*read(ledger,c,level,coeff,q,linked) for c,w in doc['arms'])
    first=measure()+int(fault)*2;second=measure()
    if first==second:return first
    third=measure()
    if third in (first,second):return third
    return None
def investigate(ledger,image,level,truth,uncertain=False):
    # Portfolio contains fallback, fresh route(s), and a dominated detour using
    # the first route. Determine which unresolved coordinate can change dispatch.
    ranges=[(2,10)]+([(3,9)] if len(truth)==2 else [])
    known={};asked=[]
    while True:
        worlds=list(product(*[(known[i],) if i in known else r for i,r in enumerate(ranges)]))
        def costs(v):return (6,*v,v[0]+3)
        winners={min(range(len(costs(v))),key=costs(v).__getitem__) for v in worlds}
        if len(winners)==1:break
        relevant=[]
        for i in range(len(ranges)):
            if i in known:continue
            if any(len({min(range(len(costs(v))),key=costs(v).__getitem__) for v in worlds if v[:i]+v[i+1:]==u})>1
                   for u in {v[:i]+v[i+1:] for v in worlds}):relevant.append(i)
        if not relevant:break
        i=max(relevant,key=lambda i:ranges[i][1]-ranges[i][0])
        measured=estimate(ledger,image,level,truth[i],fault=i==0 and level==2,
                          linked=(ranges[i][1]-truth[i] if uncertain=='hidden' else 0))
        asked.append(i)
        if measured not in ranges[i] or uncertain=='declared':return 0,6,asked,known
        known[i]=measured
    action=next(iter(winners))
    return action,costs(truth)[action],asked,known
