"""Feasibility via faulty-source covers, independent of transcript enumeration."""
from itertools import combinations
from functools import lru_cache
edges=list(combinations(range(4),2))
def feasible(obs,value):
    return any(all(z<0 or z==value or source in edge for z,edge in zip(obs,edges))
               for source in range(4))
def possible_depth(classify):
    @lru_cache(None)
    def ok(obs,d):
        needed={classify(v) for v in range(3) if feasible(obs,v)}
        if len(needed)<=1:return True
        if not d:return False
        for i,z in enumerate(obs):
            if z<0 and all(ok(obs[:i]+(a,)+obs[i+1:],d-1) for a in range(3)):return True
        return False
    return [ok((-1,)*6,d) for d in (4,5)]
for labels in [(0,1,2),(0,1,1)]:
    verdict=possible_depth(labels.__getitem__)
    print('depth 4/5 feasible:',verdict)
    assert verdict==[False,True]
# Fixed designs: if two possible bad sources cover all chosen edges, truth can be ambiguous.
for n in (5,6):
    good=sum(all(any(not(set(edge)&set(pair)) for edge in design)
                 for pair in edges) for design in combinations(edges,n))
    print('fixed designs sufficient',n,good)
    assert good==(n==6)
