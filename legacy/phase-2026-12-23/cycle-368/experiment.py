"""Exact local audit. Run with Python 3.10+; all states are abstract."""
import itertools
import json
from collections import Counter
from functools import lru_cache
from statistics import mean

sites = tuple(range(4))
maps = tuple(f for f in itertools.product(range(2), repeat=4) if sum(f)==2)
actions = tuple(itertools.product(sites, repeat=4))
receipts = [r for r in actions if r[0]==0 and all(r[i]<=1+max(r[:i]) for i in sites[1:])]
assert len(receipts)==15

def evaluate(f, receipt, action):
    # Copy sees the receipt of the chosen service action.
    counts = Counter((receipt[action[i]], f[i]) for i in sites)
    balanced = all(counts[b,0]==counts[b,1] for b in set(receipt))
    return sum(i==a for i,a in enumerate(action)), balanced

def solve(f, receipt):
    best = max((evaluate(f,receipt,a)[0],a) for a in actions if evaluate(f,receipt,a)[1])
    imbalance=sum(abs(sum((2*f[i]-1) for i in sites if receipt[i]==b)) for b in set(receipt))
    assert best[0]==4-imbalance//2
    return best

@lru_cache(None)
def tree(hypotheses):
    if len(hypotheses)==1:
        return 0, hypotheses[0]
    options=[]
    for i in sites:
        groups=[tuple(f for f in hypotheses if f[i]==x) for x in (0,1)]
        if all(groups):
            children=[tree(g) for g in groups]
            options.append((len(hypotheses)+sum(c[0] for c in children),(i,children[0][1],children[1][1])))
    return min(options)

def investigate(program, f):
    observations=[]
    while len(program)==3:
        i,left,right=program
        program=(left,right)[f[i]]
        observations.append((i,f[i]))
    return program,observations

@lru_cache(None)
def direct(hypotheses,r):
    best={h:solve(h,r)[0] for h in hypotheses}
    for a in actions:
        if all(evaluate(h,r,a)==(best[h],True) for h in hypotheses):
            return 0, ('act',a)
    options=[]
    for i in sites:
        groups=[tuple(h for h in hypotheses if h[i]==v) for v in (0,1)]
        if all(groups):
            l,b=direct(groups[0],r),direct(groups[1],r)
            options.append((len(hypotheses)+l[0]+b[0],(i,l[1],b[1])))
    return min(options)

def main():
    library=tuple(f for f in maps if f[0]!=f[1])
    rows=[]
    learned=tree(library)[1]
    reset=tree(maps)[1]
    for f in maps:
        inferred,seen=investigate(learned,f)
        checked,reset_seen=investigate(reset,f)
        assert checked==f
        possible=[h for h in maps if all(h[i]==v for i,v in seen)]
        for r in receipts:
            truebest,_=solve(f,r)
            predicted,act=solve(inferred,r)
            actual,ok=evaluate(f,r,act)
            robust=max((sum(i==a[i] for i in sites),a) for a in actions
                       if all(evaluate(h,r,a)[1] for h in possible))
            assert evaluate(f,r,robust[1])[1]
            need=any(solve(h,r)[0]>robust[0] for h in possible)
            if need:
                for i in sites:
                    matches=[h for h in possible if h[i]==f[i]]
                    if len(matches)==1 and len({h[i] for h in possible})>1 and len(possible)==2:
                        repaired=solve(matches[0],r)
                        break
                else:
                    raise ValueError(possible)
            else:
                repaired=robust
            assert evaluate(f,r,repaired[1])==(truebest,True)
            _,program=direct(maps,r)
            q=0
            while program[0]!='act':
                i,left,right=program
                program=(left,right)[f[i]]
                q+=1
            assert evaluate(f,r,program[1])==(truebest,True)
            rows.append(dict(f=f,receipt=r,in_library=f in library,queries=len(seen),reset=len(reset_seen),direct_queries=q,robust=robust[0],extra=int(need),
                             inferred=inferred,optimal=truebest,achieved=actual,copy_safe=ok))
    summary={}
    for inside in (True,False):
        sub=[s for s in rows if s['in_library']==inside]
        summary[str(inside)]=dict(cases=len(sub),queries=mean(s['queries'] for s in sub),
            reset_queries=mean(s['reset'] for s in sub),wrong_map=sum(s['inferred']!=s['f'] for s in sub),
            direct_queries=sum(s['direct_queries'] for s in sub),extra_queries=sum(s['extra'] for s in sub), robust_correct_sites=sum(s['robust'] for s in sub), optimal_correct_sites=sum(s['optimal'] for s in sub),leaking=sum(not s['copy_safe'] for s in sub))
    return dict(summary=summary,optimum_counts=dict(Counter(s['optimal'] for s in rows)),rows=rows)

if __name__=='__main__':
    print(json.dumps(main(),indent=1))
