"""Exact acquisition and field experiment. Bits 0,1,2 are route, A, B."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product
import json

MAPS=tuple(permutations(range(3)))
def writes(mapping, flags):
    return sum(1<<s for j,s in enumerate(mapping) if flags>>j&1)
def ok(state,job):
    return state>>(1+((state&1)^job))&1
def read(state,op):
    return (state>>op)&1 if op<3 else ok(state,op-3)
def maskjobs(states):
    return sum(1<<j for j in range(2) if all(ok(s,j) for s in states))
@lru_cache(None)
def outcomes(maps,old,flags):
    worlds=Counter()
    for m in maps:
        edit=writes(m,flags)
        for s in range(8):
            if (s^old)&~edit==0: worlds[s]+=1
    return worlds
def plan(worlds):
    # Reward four per authorized job; one available observation costs one.
    def decisions(op):
        by={}
        for s in worlds:
            signal=read(s,op) if op is not None else -1
            by.setdefault(signal,[]).append(s)
        actions={signal:maskjobs(states) for signal,states in by.items()}
        served=sum(worlds[s]*actions[read(s,op) if op is not None else -1].bit_count() for s in worlds)
        return F(served,sum(worlds.values())),actions
    choices=[]
    for op in [None,0,1,2,3,4]:
        service,acts=decisions(op)
        choices.append((4*service-int(op is not None),service,op,acts))
    return max(choices,key=lambda c:(c[0],c[1]))
@lru_cache(None)
def field(maps):
    net=served=probes=F(0)
    for old,flags in product(range(8),range(1,8)):
        v,s,op,actions=plan(outcomes(maps,old,flags))
        net+=v; served+=s; probes+=int(op is not None)
        for state in outcomes(maps,old,flags):
            act=actions[read(state,op) if op is not None else -1]
            assert not act & ~maskjobs([state])
    return net/56,served/56,probes/56

def split(maps,q):
    groups={}
    for m in maps: groups.setdefault(writes(m,q),[]).append(m)
    return {reply:tuple(group) for reply,group in groups.items()}

@lru_cache(None)
def commission(maps,batches):
    value=batches*field(maps)[0]
    best=(value,None)
    for q in range(1,7):
        partition=split(maps,q)
        if len(partition)==1:continue
        new=-5+sum(F(len(g),len(maps))*commission(g,batches)[0] for g in partition.values())
        if new>best[0]:best=(new,q)
    return best
def trained_map(true_map):
    support=MAPS; trace=[]
    while len(support)>1:
        q=min(range(1,7),key=lambda q:max(map(len,split(support,q).values())))
        measured=writes(true_map,q)
        trace.append([q,measured]); support=split(support,q)[measured]
    assert support==(true_map,)
    return support,trace
def stress():
    bad=lost=total=0
    for m in MAPS:
        learned,_=trained_map(m)
        for old,flag in product(range(8),[1,2,4]):
            _,_,op,acts=plan(outcomes(learned,old,flag))
            for omitted in [1,2,4]:
                if omitted==flag:continue
                for s in outcomes(learned,old,flag|omitted):
                    total+=1; signal=read(s,op) if op is not None else -1
                    act=acts.get(signal,0) # unexpected evidence -> abstain
                    actual=maskjobs([s])
                    bad+=(act&~actual).bit_count(); lost+=(actual&~act).bit_count()
    return dict(histories=total,unauthorized=bad,missed=lost)
def robust_hidden():
    net=service=cost=F()
    for old,f in product(range(8),[1,2,4]):
        worlds=Counter()
        for extra in [1,2,4]:
            if f!=extra:worlds.update(outcomes((MAPS[0],),old,f|extra))
        v,s,op,_=plan(worlds)
        net+=v; service+=s; cost+=op is not None
    return [str(n/24) for n in (net,service,cost)]
if __name__=='__main__':
    print(json.dumps(dict(plain=[str(v) for v in field(MAPS)],
        one_scan=[str(v) for v in field(split(MAPS,1)[1])],
        one_scan_other={str(a):list(map(str,field(g))) for a,g in split(MAPS,1).items()},
        full=[str(v) for v in field((MAPS[0],))],
        ledger={str(m):trained_map(m)[1] for m in MAPS},
        investment={n:[str(commission(MAPS,n)[0]),commission(MAPS,n)[1]] for n in range(1,101)},
        hidden=stress(),robust_hidden=robust_hidden()),indent=2))
