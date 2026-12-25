"""Optimize a chain of local quota gates; history cannot be delivered to a distant gate."""
from itertools import product
from fractions import Fraction as F
from collections import Counter
import json
from conveyance import pmf,UNIFORM
def chain(menus):
    value={q:sum(p*min(q,a) for a,p in pmf(UNIFORM)) for q in range(4)}
    rules=[]
    for menu in reversed(menus):
        nxt={}; schedule={}
        for q in range(4):
            nxt[q]=F(0)
            for a,p in pmf(UNIFORM):
                candidates=[(min(q-t,a)+value[t],min(q-t,a),t) for t in menu if t<=q]
                v,l,t=max(candidates); nxt[q]+=p*v; schedule[q,a]=(l,t)
        rules.insert(0,schedule); value=nxt
    average=sum(p*value[q] for q,p in pmf(UNIFORM))
    replayed=F(0)
    for q in range(4):
        for demand in product(range(4),repeat=len(menus)+1):
            residual=q; issued=0
            for rule,a in zip(rules,demand):
                l,residual=rule[residual,a]; issued+=l
            issued+=min(residual,demand[-1])
            assert issued<=q
            replayed+=F(issued,4**(len(menus)+2))
    assert average==replayed
    return average
def choices(k):
    from itertools import combinations
    return [(0,)+t for t in combinations(range(1,4),k-1)]
def best(sizes):
    return max((chain(m),m) for m in product(*(choices(k) for k in sizes)))
def concurrent():
    # Broadcast the SAME one-unit grant to two remote sites after one local decision.
    unsafe=excess=single=F(0)
    for q,a,b,c in product(range(4),repeat=4):
        grant=int(q>a);home=min(q,a)
        actual=home+min(b,grant)+min(c,grant)
        excess+=F(max(actual-q,0),256)
        unsafe+=F(actual>q,256)
        single+=F(home+min(b,grant),256)
    return dict(probability=str(unsafe),expected_excess=str(excess),single=str(single))
if __name__=='__main__':
    print(json.dumps(dict(chain={str(sizes):[str(v),m] for sizes in [(1,1),(2,2),(2,4),(4,2),(4,4)] for v,m in [best(sizes)]},copied=concurrent()),indent=2))
