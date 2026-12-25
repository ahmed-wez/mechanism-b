"""Physically replay remedy chains and check bounds against exhaustive choices."""
from fractions import Fraction as F
from itertools import combinations, product
import json


def move(n, vacancy, target, rights, deadline):
    # Incumbent e may occupy e or e+1; the vacancy fixes the initial matching.
    places=[e if e<vacancy else e+1 for e in range(n-1)]
    path=list(range(vacancy,target)) if target>vacancy else list(range(vacancy-1,target-1,-1))
    if len(path)>deadline or not set(path)<=set(rights):
        return None
    for e in path:
        assert vacancy not in places and vacancy in (e,e+1)
        places[e],vacancy=vacancy,places[e]
        assert len(set(places))==n-1
    assert vacancy==target
    return len(path)


def formula(n,b,q):
    left=(n-1-b)//2
    right=n-1-b-left
    return (F(1)+b+sum(q**j for side in (left,right) for j in range(1,side+1)))/n


def solve_spot(n,b,q):
    best=F(0)
    for root,rights in product(range(n),combinations(range(n-1),b)):
        total=0
        rights=set(rights)
        for t in range(n):
            edges=set(range(min(root,t),max(root,t)))
            total+=q**len(edges-rights)
        best=max(best,total/n)
    return best


def check_labels(n, groups):
    out=[]
    for group in groups:
        plans=[]
        # Verify optimal option count first and shortest guaranteed deadline second.
        for b in range(n):
            for rights in combinations(range(n-1),b):
                for root in range(n):
                    steps=[move(n,root,t,rights,n) for t in group]
                    if None not in steps:
                        plans.append((b,max(steps),root,rights))
            if plans:break
        b,deadline,root,rights=min(plans)
        assert b==max(group)-min(group) and deadline==(b+1)//2
        out.append(dict(group=group,vacancy=root,rights=rights,steps=deadline))
    return out


if __name__=='__main__':
    checks=0
    for n in range(2,10):
        for b in range(n):
            for q in (F(0),F(1,2),F(2,3),F(1)):
                assert solve_spot(n,b,q)==formula(n,b,q)
                checks+=1
    examples={str(b):str(formula(9,b,F(1,2))) for b in (0,2,4,8)}
    groups={'district':[[0,1,2],[3,4,5],[6,7,8]],'interlaced':[[0,3,6],[1,4,7],[2,5,8]]}
    print(json.dumps(dict(checks=checks,spot=examples,
                          labels={k:check_labels(9,v) for k,v in groups.items()}),indent=2))
