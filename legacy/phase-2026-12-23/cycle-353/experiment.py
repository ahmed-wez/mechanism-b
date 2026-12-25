"""Exact identification and economic value of a learned transition across 32 new services."""
from fractions import Fraction as F
from itertools import permutations
from functools import cache
import json

worlds = tuple(permutations(range(4)))
all_states = (1 << len(worlds)) - 1
def signal(p,mask,port):
    return (mask >> p[port]) & 1

def pattern(mask,port):
    return sum(signal(p,mask,port) << i for i,p in enumerate(worlds))

prep = sorted({pattern(m,k) for m in range(16) if m.bit_count()==2 for k in range(4)})
# All eight held-out source tables. Round-robin port order.
jobs = tuple(pattern(m,k) for m in range(16) if m.bit_count() in (1,3) for k in range(4))
price = F(1,16)
def branches(s,q):
    return tuple(x for x in (s&q,s&~q) if x)

@cache
def online(s,t):
    if t==len(jobs): return F(0),False
    cells=branches(s,jobs[t])
    n=s.bit_count()
    v=max(F(1,2),F(3,4)*max(b.bit_count() for b in cells)/n)
    best=(v+online(s,t+1)[0],False)
    if len(cells)==2:
        buy=F(3,4)-price+sum(F(b.bit_count(),n)*online(b,t+1)[0] for b in cells)
        if buy>best[0]: best=buy,True
    return best

@cache
def build(s):
    best=online(s,0)[0],None
    for q in prep:
        cells=branches(s,q)
        if len(cells)==2:
            buy=-price+sum(F(b.bit_count(),s.bit_count())*build(b)[0] for b in cells)
            if buy>best[0]: best=buy,q
    return best

def replay(i,prepare,shift=None):
    s=all_states
    pre=on=miss=fair=0
    while prepare:
        q=build(s)[1]
        if q is None:break
        s=s&q if (q>>i)&1 else s&~q
        pre+=1
    true=i if shift is None else shift
    for t,q in enumerate(jobs):
        ans=(q>>true)&1
        if online(s,t)[1]:
            s=s&q if ans else s&~q
            on+=1
        else:
            ones=(s&q).bit_count()
            zeros=s.bit_count()-ones
            if 3*max(ones,zeros)<2*s.bit_count(): fair+=1
            elif int(ones>zeros)!=ans: miss+=1
    net=F(3,4)*(32-fair-miss)+F(fair,2)-price*(pre+on)
    return [pre,on,miss,fair,net]

def evaluate(prepare,shift=False):
    rows=[replay(i,prepare,j) for i in range(24) for j in (range(24) if shift else [i]) if not shift or j!=i]
    means=[sum(F(v) for v in col)/len(rows) for col in zip(*rows)]
    return dict(means=list(map(str,means)),lowest_net=str(min(r[-1] for r in rows)),max_reads=max(r[0]+r[1] for r in rows))
if __name__=='__main__':
    results={k:evaluate(b) for k,b in [('joint',True),('direct_online',False)]}
    for key,v in [('joint',build(all_states)[0]),('direct_online',online(all_states,0)[0])]:
        assert str(v)==results[key]['means'][-1]
    results['unannounced_change']=evaluate(True,True)
    print(json.dumps(results,indent=2))
