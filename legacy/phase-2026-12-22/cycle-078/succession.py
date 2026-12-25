"""Sequential orders using the restored physical reference from T2-076."""
from functools import lru_cache
from itertools import combinations
from fractions import Fraction as F
import json
from inheritance import mate,pairings,restriction
from discovery import observe

HYP=tuple(pairings(tuple(range(6))))
TESTS=[(i,s) for i in range(6) for size in (1,2)
       for s in combinations([j for j in range(6) if i!=j],size)]
ALL=tuple(range(len(HYP)))
@lru_cache(None)
def plan(ids,targets):
    if len({restriction(HYP[h],targets) for h in ids})==1:return 0,0,None
    best=None
    for port,drives in TESTS:
        yes=tuple(h for h in ids if mate(HYP[h],port) in drives)
        if not yes or yes==ids:continue
        no=tuple(h for h in ids if h not in yes)
        a,b=plan(yes,targets),plan(no,targets)
        choice=(len(ids)+a[0]+b[0],1+max(a[1],b[1]),(port,drives))
        if best is None or choice<best:best=choice
    return best

def execute(h,mode,reserve):
    cash=reserve;ids=ALL;tests=jobs=0
    for wave,port in enumerate((0,2,4)):
        if mode=='reset':ids=ALL
        targets=tuple(range(6)) if mode=='precompute' else (port,)
        while (op:=plan(ids,targets)[2]) is not None:
            if cash==0:return tests,jobs,cash
            cash-=1;tests+=1
            i,s=op;response=observe(h,s,i)
            ids=tuple(v for v in ids if (mate(HYP[v],i) in s)==(response==-1))
        # Each order queries a different active port, with a fresh split and true total.
        partner=mate(HYP[ids[0]],port)
        total=wave+4;lot=[0]*6
        for j,(a,b) in enumerate(h):
            lot[a]=(wave+j+1)%(1+total);lot[b]=total-lot[a]
        assert 3*(lot[port]+lot[partner])==sum(lot)
        jobs+=1;cash+=1
    return tests,jobs,cash
def run():
    out={}
    for mode in ('reset','transfer','precompute'):
        rows=[]
        for reserve in range(2,9):
            runs=[execute(h,mode,reserve) for h in HYP]
            rows.append(dict(reserve=reserve,completed=sum(j==3 for t,j,c in runs),
                             mean_paid_assays=str(F(sum(t for t,j,c in runs),15)),
                             mean_service=str(F(sum(j for t,j,c in runs),15))))
        out[mode]=rows
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
